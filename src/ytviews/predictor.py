"""Load a trained model and answer creator-facing questions about a (planned) video."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import asdict, dataclass, field, replace
from dataclasses import fields as dataclass_fields
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import joblib
import numpy as np
import pandas as pd

from .blend import BlendedRegressor
from .features import SAME_UPLOAD_DAYS, FeatureBuilder, history_from_recent, numeric_frame

PUBLISH_NOW_SLACK = timedelta(minutes=5)  # a publish time this old still counts as "now"

if TYPE_CHECKING:
    from .train import NeuralRegressor

MODEL_FILE = "model.pt"
FEATURES_FILE = "features.joblib"
META_FILE = "meta.json"
GBM_FILE = "gbm.joblib"


# Every file a saved model is loaded from, the optional ONNX export included.
_STAMPED_FILES = (MODEL_FILE, FEATURES_FILE, META_FILE, GBM_FILE,
                  "network.onnx", "network.onnx.data", "network.json")  # fmt: skip


def is_incompatible_save(exc: BaseException) -> bool:
    """Whether a load error means the files were saved by an incompatible ytviews (classes or
    layers that changed), as opposed to a missing optional package, memory, or a bad setting."""
    import pickle

    if isinstance(exc, ModuleNotFoundError):
        # a renamed ytviews module, or a private module an upgraded package dropped; only a
        # whole package that isn't installed here is "missing", not incompatible
        import importlib.util

        top = (exc.name or "").split(".")[0]
        return top == "ytviews" or (bool(top) and "." in (exc.name or "")
                                    and importlib.util.find_spec(top) is not None)  # fmt: skip
    if isinstance(exc, ImportError | MemoryError | OSError):
        return False
    if isinstance(exc, RuntimeError):
        return "state_dict" in str(exc)  # the network's layers changed shape
    import json

    if isinstance(exc, json.JSONDecodeError):
        return True  # a damaged meta.json (an interrupted save): retraining rewrites it
    if isinstance(exc, ValueError):  # mostly settings (YTVIEWS_BACKEND), except these
        return "pickle protocol" in str(exc)
    if type(exc).__name__ == "LightGBMError":  # a GBM saved by an incompatible LightGBM
        return True
    # TypeError: a saved class whose constructor or __setstate__ changed
    return isinstance(
        exc, pickle.UnpicklingError | AttributeError | IndexError | KeyError | EOFError | TypeError
    )


def model_is_outdated(path: str | Path) -> bool:
    """True if the model at ``path`` was saved by an older ytviews with a different feature set,
    or one whose saved classes no longer load at all (either way it can't predict until
    retrained, which ``ytviews update`` does). Only reads its feature builder, not the network."""
    import joblib

    try:
        features = joblib.load(Path(path) / FEATURES_FILE)
    except Exception as exc:  # noqa: BLE001 - missing, or a package not installed: not outdated
        return is_incompatible_save(exc)
    return bool(getattr(features, "outdated", False))


def model_files_age(path: str | Path) -> float | None:
    """Seconds since any of a saved model's files was last written, copied or touched (None if
    there are none). Negative when a file's time is in the future (clock skew)."""
    import time

    newest = None
    for name in _STAMPED_FILES:
        try:
            st = (Path(path) / name).stat()
        except OSError:
            continue
        t = max(st.st_mtime, st.st_ctime)
        newest = t if newest is None else max(newest, t)
    return None if newest is None else time.time() - newest


def model_stamp(path: str | Path) -> str:
    """A fingerprint of a saved model's files (modification and change times, sizes): it changes
    whenever the model is retrained, exported or copied in place, so a server can reload. The
    change time catches copies that keep the original modification times (``rsync -a``)."""
    stamps = []
    for name in _STAMPED_FILES:
        try:
            st = (Path(path) / name).stat()
            stamps.append(f"{st.st_mtime_ns}:{st.st_ctime_ns}:{st.st_size}")
        except OSError:  # missing, or removed mid-swap
            stamps.append("-")
    return ".".join(stamps)


def _torch_installed() -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec("torch") is not None
    except (ImportError, ValueError):
        return False


@dataclass
class VideoInput:
    """Everything the model needs to know about a video (none of it requires it to be live)."""

    title: str
    # At publish time, as in training (estimated there from the channel's snapshots): for a
    # video already out, a later count includes subscribers the video itself brought in
    subscribers: float | None = None
    description: str = ""
    tags: list[str] = field(default_factory=list)
    category_id: str = "24"  # Entertainment
    duration_s: float | None = None
    published_at: datetime | None = None  # defaults to "now"
    age_days: float = 7.0  # predict the view count this many days after publishing
    channel_video_count: float | None = None
    channel_total_views: float | None = None
    recent_video_views: list[float] = field(default_factory=list)  # newest first
    recent_video_age_days: list[float] = field(default_factory=list)
    caption: bool = False
    hd: bool = True
    thumbnail_path: str | None = None
    language: str | None = None  # e.g. "en", "es-419"; None = not specified
    is_short: bool | None = None  # None = guess from duration
    # Days between the channel's previous upload and this one. None: worked out from
    # ``recent_video_age_days`` (the newest upload's age now, plus the wait until
    # ``published_at``) when given, else unknown.
    days_since_last_upload: float | None = None
    # True: ``recent_video_*`` already describe the uploads before this video, as they were
    # when it went up, ages included (a stored video, as in training); they're used as given.
    # False: they're the channel's uploads now, with ages as of now, and any that came after
    # ``published_at`` are left out.
    history_as_of_publish: bool = False
    # When the channel numbers and ``recent_video_*`` ages were measured (default: now). A
    # grid of publish slots from an older snapshot (the weekly digest) counts from it.
    as_of: datetime | None = None

    def to_json(self) -> str:
        """Stable JSON form (used as a cache key); ``from_json`` restores it exactly."""
        fields = asdict(self)
        for key in ("published_at", "as_of"):
            if fields[key] is not None:
                fields[key] = fields[key].isoformat()
        return json.dumps(fields, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> VideoInput:
        """Restore ``to_json`` output. Unknown keys are ignored, so JSON stored by an older or
        newer version (recorded plans) still loads."""
        known = {f.name for f in dataclass_fields(cls)}
        fields = {k: v for k, v in json.loads(text).items() if k in known}
        for key in ("published_at", "as_of"):
            if fields.get(key):
                fields[key] = datetime.fromisoformat(fields[key])
        return cls(**fields)

    def _now(self) -> datetime:
        now = self.as_of or datetime.now(timezone.utc)
        return now if now.tzinfo else now.replace(tzinfo=timezone.utc)

    def to_row(self) -> dict[str, Any]:
        views, ages = self.recent_video_views or [], self.recent_video_age_days or []
        if views and ages and len(views) != len(ages):
            raise ValueError(
                f"recent_video_age_days has {len(ages)} values but recent_video_views has "
                f"{len(views)}: give one age per upload"
            )
        now = self._now()  # read once: gap and count compare against the same time
        published = self.published_at or now
        if published.tzinfo is None:
            published = published.replace(tzinfo=timezone.utc)
        # Training data is in UTC, so hour/weekday features must be computed in UTC too.
        published = published.astimezone(timezone.utc)
        wait = 0.0 if self.history_as_of_publish else (published - now).total_seconds() / 86400
        count, total = self.channel_video_count, self.channel_total_views
        # "publish now" timestamps are a moment old by the time they get here: not yet out
        planned = published >= now - PUBLISH_NOW_SLACK
        if planned:
            wait = max(wait, 0.0)
        # denominators: count - 1 when the count includes the video and total excludes it
        others = 1.0 if planned else 0.0
        if count is not None:
            # Training counts the video itself (features._video_count_at_publish); a planned
            # video isn't in the channel's count yet, so it is added here.
            count = float(count) + planned
            if not planned and not self.history_as_of_publish and ages:
                # A video already out: as in training, the count and total views are as of
                # its publishing (later uploads left out) and its own views aren't "others".
                # The count needs only the ages; the total, the views too.
                a = np.asarray(ages, float) + wait
                later, own = a < -SAME_UPLOAD_DAYS, np.abs(a) <= SAME_UPLOAD_DAYS
                count = max(count - float(later.sum()), 1.0)  # clipped as in training
                if total is not None and len(views) == len(ages):
                    v = np.asarray(views, float)
                    total = float(total) - float(v[later].sum()) - float(v[own].sum())
                    others = 1.0 if own.any() else 0.0  # its own views unknown: still in total
        # others' views / others (count includes the video itself); 0 views is a real 0, but
        # a total below the uploads taken out of it doesn't fit: unknown, as in training
        avg = (
            float(total) / (count - others)
            if total is not None and count is not None and count - others > 0 and total >= 0
            else np.nan
        )
        row = {
            "title": self.title,
            "description": self.description,
            "tags": "|".join(self.tags),
            "category_id": str(self.category_id),
            "duration_s": np.nan if self.duration_s is None else float(self.duration_s),
            "published_at": pd.Timestamp(published),
            "fetched_at": pd.Timestamp(published + timedelta(days=self.age_days)),
            "subscribers": np.nan if self.subscribers is None else float(self.subscribers),
            # Training counts the video itself (features._video_count_at_publish); a planned
            # video isn't in the channel's count yet, so it is added here.
            "channel_video_count": np.nan if count is None else count,
            "channel_avg_views": avg,
            "caption": float(self.caption),
            "definition": "hd" if self.hd else "sd",
            "thumbnail_path": str(self.thumbnail_path) if self.thumbnail_path else None,
            "default_language": self.language or "",
            "is_short": np.nan if self.is_short is None else float(self.is_short),
        }
        row.update(history_from_recent(self.recent_video_views, self.recent_video_age_days, wait))
        # history as of publish: its ages are gaps already (no wait to add)
        at = max(published, now) if planned else published  # "now", a moment old: now
        row["gap_days"] = self._gap_days(at, published if self.history_as_of_publish
                                         else now)  # fmt: skip
        return row

    def input_notes(self) -> tuple[str, ...]:
        """Caveats about the inputs themselves (shown with the prediction)."""
        now = self._now()
        published = self.published_at or now
        published = published if published.tzinfo else published.replace(tzinfo=timezone.utc)
        out = not self.history_as_of_publish and published < now - PUBLISH_NOW_SLACK
        if out and self.recent_video_views and not self.recent_video_age_days:
            return ("recent uploads given without their ages: for a video already out, the "
                    "ones after it (and the video itself) can't be left out of its channel "
                    "history, as in training; give recent_video_age_days",)  # fmt: skip
        return ()

    def with_fixed_gap(self, at: datetime | None = None) -> VideoInput:
        """This video with the gap since the channel's last upload fixed at its value for a
        publish time of ``at`` (default: ``published_at``, else now).

        Comparing publish slots should compare the slots (hour, weekday): left free, the gap
        grows with every hour of waiting, and a later slot would win or lose on that alone.
        """
        if self.days_since_last_upload is not None or not self.recent_video_age_days:
            return self
        now = self._now()
        if self.history_as_of_publish and self.published_at is not None:  # ages are at publish
            now = self.published_at
            now = now if now.tzinfo else now.replace(tzinfo=timezone.utc)
        when = at or self.published_at or now
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        gap = self._gap_days(when, now)
        return self if np.isnan(gap) else replace(self, days_since_last_upload=gap)

    def _gap_days(self, published: datetime, now: datetime | None = None) -> float:
        if self.days_since_last_upload is not None:
            return max(float(self.days_since_last_upload), 0.0)
        if not self.recent_video_age_days:  # only the ages matter, not the views
            return np.nan
        # Gap at publish time: an upload's age now, plus the wait until publishing (minus the
        # time since, for a video already out). Uploads that came after this video (negative)
        # are skipped, so the newest one before it counts.
        now = now or datetime.now(timezone.utc)
        wait = (published - now).total_seconds() / 86400
        gaps = [float(a) + wait for a in self.recent_video_age_days]
        # over an hour before it, as training measures gaps (an upload within the hour is a
        # twin, and for a live video the list may include the video itself)
        gaps = [g for g in gaps if g > SAME_UPLOAD_DAYS]
        return min(gaps) if gaps else np.nan


def _pinned(video: VideoInput) -> VideoInput:
    """``video`` with one fixed "now": versions of it compared side by side are otherwise
    each scored at their own moment, and an undated video's publish hour, weekday and gap can
    change between them (a minute or hour boundary), which would rank them by timing."""
    return video if video.as_of else replace(video, as_of=datetime.now(timezone.utc))


@dataclass
class Prediction:
    low: float
    median: float
    high: float
    coverage: float
    notes: tuple[str, ...] = ()  # e.g. inputs outside the training data

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def _check_onnx_encoders(features) -> None:
    """Without PyTorch, a model whose encoders are PyTorch models (sentence-transformers,
    CLIP) loads and then fails on every prediction: refuse it at load instead."""
    import importlib.util

    if importlib.util.find_spec("sentence_transformers") is not None:
        return
    needs = [f"{what} encoder {kind!r}" for what, kind, ok in (
        ("text", str(getattr(features, "encoder_kind", "tfidf")), ("tfidf",)),
        ("thumbnail", str(getattr(features, "image_kind", "none")).removesuffix("+ocr"),
         ("stats", "stats+faces", "none")),
    ) if kind not in ok]  # fmt: skip
    if needs:
        raise ImportError(
            f"the model's {' and '.join(needs)} needs PyTorch and sentence-transformers, which "
            "aren't installed; install them, or train with --text-encoder tfidf "
            "--image-encoder stats to serve without them"
        )


class Predictor:
    def __init__(
        self,
        features: FeatureBuilder,
        regressor: NeuralRegressor | BlendedRegressor,
        meta: dict[str, Any],
    ) -> None:
        self.features = features
        self.regressor = regressor
        self.meta = meta

    # ------------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        reg = self.regressor
        if not hasattr(getattr(reg, "nn", reg), "state"):
            raise ValueError("a model loaded with the ONNX backend can't be saved; load it with "
                             "backend='torch'")  # fmt: skip
        path.mkdir(parents=True, exist_ok=True)
        # Everything is written to a folder beside it first and moved in only once complete: a
        # save that fails part-way (full disk, killed `update`) leaves the old model whole
        # instead of new files mixed with old ones that may still load.
        tmp = Path(tempfile.mkdtemp(dir=path.parent, prefix=f".{path.name}.saving-"))
        try:
            self._write(tmp)
            gbm = (tmp / GBM_FILE).exists()
            # Files the new model doesn't have go first: an old ONNX export (or LightGBM part)
            # left beside a half-moved new model would load with it
            for stale in ("network.onnx", "network.onnx.data", "network.json"):
                (path / stale).unlink(missing_ok=True)
            if not gbm:
                (path / GBM_FILE).unlink(missing_ok=True)
            for name in (GBM_FILE, MODEL_FILE, FEATURES_FILE, META_FILE):  # meta.json last
                if (tmp / name).exists():
                    os.replace(tmp / name, path / name)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        return path

    def _write(self, path: Path) -> None:
        reg = self.regressor
        if isinstance(reg, BlendedRegressor):
            joblib.dump(
                {
                    "model": reg.gbm,
                    "weight": reg.weight,
                    "interval_adjust": reg.interval_adjust,
                    "interval_scale": reg.interval_scale,
                    "age_floor": reg.age_floor,
                    "half_width_floor": getattr(reg, "half_width_floor", None),
                },  # fmt: skip
                path / GBM_FILE,
            )
            reg = reg.nn
        import torch

        torch.save(reg.state(), path / MODEL_FILE)
        joblib.dump(self.features, path / FEATURES_FILE)
        (path / META_FILE).write_text(
            json.dumps(self.meta, indent=2, default=str), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path, backend: str | None = None) -> Predictor:
        """Load a saved model. ``backend``: "torch", "onnx" (needs ``ytviews export-onnx``
        and onnxruntime, but not PyTorch) or "auto" (default; also ``YTVIEWS_BACKEND``):
        PyTorch when installed, else ONNX."""
        path = Path(path)
        if not (path / MODEL_FILE).exists():
            raise FileNotFoundError(
                f"No trained model at {path}. Train one first with `ytviews train` "
                "(or `ytviews demo` for a synthetic-data model)."
            )
        backend = (backend or os.environ.get("YTVIEWS_BACKEND") or "auto").lower()
        if backend not in ("auto", "torch", "onnx"):
            raise ValueError(f"unknown backend {backend!r}; use auto, torch or onnx")
        if backend == "auto":
            backend = "torch" if _torch_installed() else "onnx"
        features = joblib.load(path / FEATURES_FILE)
        meta = json.loads((path / META_FILE).read_text(encoding="utf-8"))
        reg: Any
        if backend == "onnx":
            from .onnx_backend import OnnxNetwork

            _check_onnx_encoders(features)
            reg = OnnxNetwork.load(path)
        else:
            import torch

            from .train import NeuralRegressor

            state = torch.load(path / MODEL_FILE, map_location="cpu", weights_only=False)
            reg = NeuralRegressor.from_state(state)
        if (path / GBM_FILE).exists():
            gbm = joblib.load(path / GBM_FILE)
            reg = BlendedRegressor(
                reg, gbm["model"], features, gbm["weight"], gbm.get("interval_adjust", 0.0),
                gbm.get("interval_scale"), gbm.get("age_floor"), gbm.get("half_width_floor"),
            )  # fmt: skip
        return cls(features, reg, meta)

    # ------------------------------------------------------------------ prediction
    @property
    def target(self) -> str:
        """What the model predicts: "views" (default), "likes" or "comments"."""
        return self.meta.get("target", "views")

    @property
    def coverage(self) -> float:
        q = self.regressor.quantiles
        return q[-1] - q[0]

    def predict_frame(self, df: pd.DataFrame, num: pd.DataFrame | None = None) -> np.ndarray:
        """Quantiles of *views* (not log) for each row of a prepared frame."""
        q = self.regressor.predict_quantiles(self.features.transform(df, num))
        return np.expm1(q).clip(min=0)

    def predict(self, videos: VideoInput | list[VideoInput]) -> list[Prediction]:
        videos = [videos] if isinstance(videos, VideoInput) else videos
        if not videos:  # an empty frame has no columns to build features from
            return []
        df = pd.DataFrame([v.to_row() for v in videos])
        num = numeric_frame(df)  # built once, for the model and for the range notes
        q = self.predict_frame(df, num)
        m = self.regressor.quantiles.index(0.5)
        notes = self.features.range_notes(df, num)
        return [
            Prediction(
                float(r[0]), float(r[m]), float(r[-1]), self.coverage, tuple(n) + v.input_notes()
            )  # fmt: skip
            for r, n, v in zip(q, notes, videos, strict=True)
        ]

    def explain(self, video: VideoInput, reference: VideoInput | None = None):
        """Which feature groups push this prediction up or down (see :mod:`ytviews.explain`).

        Relative to an average video of the same age, or to ``reference`` if given.
        """
        from .explain import explain

        return explain(self, video, reference)

    def track(
        self,
        video: VideoInput,
        observed_views: float,
        observed_age_days: float,
        days: tuple[float, ...] = (1, 3, 7, 14, 30, 90, 180, 365),
    ):
        """Forecast a live video's future views from its views so far."""
        from .nowcast import track

        return track(self, video, observed_views, observed_age_days, days)

    def publish_times(
        self,
        video: VideoInput,
        timezone_name: str = "UTC",
        start: datetime | None = None,
        days: int = 7,
    ) -> pd.DataFrame:
        """Predicted views for every hour of the ``days`` x 24 local hours after ``start``
        (from the next whole hour: the rest of today counts).

        Hours are counted on the local wall clock, so a daylight-saving change inside the
        range never skips or repeats a weekday and hour. The gap since the channel's last
        upload is held at its value for the first slot, so slots differ only in their hour
        and day: ``median`` ranks the slots, and for a channel with recent uploads it is not
        quite what ``predict`` gives for that time (re-score a chosen slot with
        ``with_fixed_gap(t)`` for that).
        """
        from zoneinfo import ZoneInfo

        tz = ZoneInfo(timezone_name)
        if start is not None:
            # a naive start is local time in timezone_name (not the server's zone), and the
            # video's ages and counts are as of it unless the video says otherwise
            start = start if start.tzinfo else start.replace(tzinfo=tz)
            video = video if video.as_of is not None else replace(video, as_of=start)
        start = (start or datetime.now(tz)).astimezone(tz)
        # the next whole hour, today included (it used to skip to midnight); strictly after
        # start's hour, so a clock a few seconds either side of the hour gives the same grid
        hour0 = start.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
        # Wall-clock hours from there. An hour skipped by a daylight-saving jump doesn't exist
        # and is left out (it would otherwise come back as the next hour, twice); a repeated
        # hour is evaluated once, at its first occurrence.
        first = hour0.astimezone(tz).replace(tzinfo=None)
        slots = []
        for k in range(days * 24):
            wall = first + timedelta(hours=k)
            local = wall.replace(tzinfo=tz)
            if local.astimezone(timezone.utc).astimezone(tz).replace(tzinfo=None) == wall:
                slots.append(local)
        video = video.with_fixed_gap(slots[0])
        preds = self.predict([replace(video, published_at=t) for t in slots])
        out = pd.DataFrame(
            {
                "weekday": [t.strftime("%A") for t in slots],
                "weekday_index": [t.weekday() for t in slots],
                "hour": [t.hour for t in slots],
                "published_at": slots,
                "median": [p.median for p in preds],
            }
        )
        out["vs_best"] = out["median"] / out["median"].max()
        return out.sort_values(["weekday_index", "hour"]).reset_index(drop=True)

    def compare_thumbnails(self, base: VideoInput, paths: list[str]) -> pd.DataFrame:
        """Rank alternative thumbnails for the same video."""
        if not self.features.uses_thumbnails:
            raise ValueError("this model was trained without thumbnails")
        base = _pinned(base)
        preds = self.predict([replace(base, thumbnail_path=str(p)) for p in paths])
        df = pd.DataFrame(
            {
                "thumbnail": [str(p) for p in paths],
                "low": [p.low for p in preds],
                "median": [p.median for p in preds],
                "high": [p.high for p in preds],
            }
        )
        df["vs_best"] = df["median"] / df["median"].max()
        return df.sort_values("median", ascending=False, kind="stable").reset_index(drop=True)

    def compare_titles(self, base: VideoInput, titles: list[str]) -> pd.DataFrame:
        """Rank alternative titles for the same video (an offline A/B test)."""
        base = _pinned(base)
        preds = self.predict([replace(base, title=t) for t in titles])
        df = pd.DataFrame(
            {
                "title": titles,
                "low": [p.low for p in preds],
                "median": [p.median for p in preds],
                "high": [p.high for p in preds],
            }
        )
        df["vs_best"] = df["median"] / df["median"].max()
        return df.sort_values("median", ascending=False, kind="stable").reset_index(drop=True)

    def compare_grid(
        self, base: VideoInput, titles: list[str], thumbnails: list[str]
    ) -> pd.DataFrame:
        """Score every title x thumbnail pair together (they interact through the network).

        ``interaction`` is how much better (>1) or worse (<1) a pair does than its title's and
        thumbnail's average effects alone would suggest: a title that only works with a
        particular thumbnail shows up here.
        """
        if not self.features.uses_thumbnails:
            raise ValueError("this model was trained without thumbnails")
        if not titles or not thumbnails:
            raise ValueError("give at least one title and one thumbnail")
        pairs = [(t, str(th)) for t in titles for th in thumbnails]
        base = _pinned(base)
        preds = self.predict([replace(base, title=t, thumbnail_path=th) for t, th in pairs])
        df = pd.DataFrame(
            {
                "title": [t for t, _ in pairs],
                "thumbnail": [th for _, th in pairs],
                "low": [p.low for p in preds],
                "median": [p.median for p in preds],
                "high": [p.high for p in preds],
            }
        )
        log_m = np.log1p(df["median"])
        additive = (
            log_m.groupby(df["title"]).transform("mean")
            + log_m.groupby(df["thumbnail"]).transform("mean")
            - log_m.mean()
        )
        df["interaction"] = np.exp(log_m - additive)
        df["vs_best"] = df["median"] / df["median"].max()
        return df.sort_values("median", ascending=False, kind="stable").reset_index(drop=True)

    def trajectory(
        self, base: VideoInput, days: tuple[float, ...] = (1, 3, 7, 14, 30, 90, 180, 365)
    ) -> pd.DataFrame:
        """Predicted cumulative views at several ages after publishing."""
        days = tuple(sorted(days))  # the running maximum below assumes increasing ages
        preds = self.predict([replace(base, age_days=float(d)) for d in days])
        out = pd.DataFrame(
            {
                "days": list(days),
                "low": [p.low for p in preds],
                "median": [p.median for p in preds],
                "high": [p.high for p in preds],
            }
        )
        # Cumulative views cannot go down. The default network guarantees it (growth curve);
        # this keeps models trained without the growth head consistent too.
        for col in ("low", "median", "high"):
            out[col] = np.maximum.accumulate(out[col].to_numpy())
        return out
