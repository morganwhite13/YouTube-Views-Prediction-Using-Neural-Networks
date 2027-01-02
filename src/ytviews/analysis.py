"""Analyses built on a trained model: channel outliers and batch predictions from a CSV."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .features import add_channel_history
from .predictor import Predictor, VideoInput

_LIST_FIELDS = {"tags", "recent_video_views", "recent_video_age_days"}
_FLOAT_LIST_FIELDS = {"recent_video_views", "recent_video_age_days"}


def outliers(
    predictor: Predictor,
    df: pd.DataFrame,
    channel_id: str | None = None,
    *,
    latest_only: bool = False,
) -> pd.DataFrame:
    """Each video's actual views against what the model expected for it.

    ``df`` is a dataset as returned by ``VideoStore.load_dataset(all_snapshots=True)``, with
    ``latest_only=True`` to score each video once: channel history then uses each earlier
    upload's views when the video went up, as training does. ``factor`` > 1 means the
    video beat expectations. If the model was trained on these same videos the expectations are
    in-sample and somewhat flattering, so treat small factors as noise.
    """
    if predictor.target != "views":
        raise ValueError(f"this needs a views model; this model predicts {predictor.target}")
    df = add_channel_history(df)  # from every snapshot given: history as of each publish date
    if latest_only:  # then score each video once, at its newest snapshot
        df = df.sort_values("fetched_at").drop_duplicates("video_id", keep="last")
    if channel_id is not None:  # "" is the channel-less videos, not every channel
        df = df[df["channel_id"] == channel_id]
        if df.empty:
            raise ValueError(f"no stored videos for channel {channel_id}")
    df = df.reset_index(drop=True)
    q = predictor.predict_frame(df)
    out = pd.DataFrame(
        {
            "video_id": df["video_id"],
            "channel_title": df["channel_title"],
            "title": df["title"],
            "published_at": df["published_at"].dt.date,
            "views": df["views"].astype(np.int64),
            "expected": q[:, predictor.regressor.quantiles.index(0.5)],
            "low": q[:, 0],
            "high": q[:, -1],
        }
    )
    out["factor"] = (out["views"] + 1) / (out["expected"] + 1)
    out["verdict"] = np.select(
        [out["views"] > out["high"], out["views"] < out["low"]],
        ["beat expectations", "below expectations"],
        "as expected",
    )
    return out.sort_values("factor", ascending=False).reset_index(drop=True)


# fmt: off
_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "my", "your", "our",
    "is", "are", "was", "i", "you", "we", "it", "this", "that", "at", "by", "from", "how", "what",
    "why", "vs", "not", "be", "me", "new", "part", "ep", "episode", "video",
}
# fmt: on


def title_terms(table: pd.DataFrame, min_count: int = 3, top: int = 5) -> pd.DataFrame:
    """Title words linked to beating (or missing) the model's expectation on one channel.

    ``table`` is the output of :func:`outliers`. For each word used in at least ``min_count``
    titles (and not in nearly all of them), ``lift`` compares the typical ``factor`` of videos
    with the word against those without it. The model already accounts for the words it
    understands, so a strong lift points at something specific to this audience. With few
    videos these are hints, not findings: ``n`` says how many videos back each one.
    """
    if len(table) < 2 * min_count:
        return pd.DataFrame(columns=["term", "n", "lift"])
    # a NULL title has no words (not NaN, which can't be iterated)
    words = table["title"].fillna("").astype(str).str.lower().str.findall(r"#?[^\W_][\w']+")
    words = words.map(lambda ws: {w for w in ws if len(w) > 2 and w not in _STOPWORDS})
    log_factor = np.log(table["factor"].to_numpy())
    counts = pd.Series([w for ws in words for w in ws]).value_counts()
    rows = []
    for term, n in counts.items():
        if n < min_count or n > len(table) - min_count:
            continue
        has = words.map(lambda ws, t=term: t in ws).to_numpy()
        lift = np.median(log_factor[has]) - np.median(log_factor[~has])
        rows.append((term, int(n), float(np.exp(lift))))
    out = pd.DataFrame(rows, columns=["term", "n", "lift"])
    if out.empty:
        return out
    out = out.sort_values("lift", ascending=False)
    best = out[out["lift"] > 1].head(top)
    worst = out[out["lift"] < 1].tail(top)
    return pd.concat([best, worst]).drop_duplicates("term").reset_index(drop=True)


_TRUE = {"1", "1.0", "true", "yes", "y", "t", "on"}
_FALSE = {"0", "0.0", "false", "no", "n", "f", "off"}


def _number(name: str, text: str) -> float:
    try:
        x = float(text)
    except ValueError:
        raise ValueError(f"{name}: {text!r} is not a number") from None
    # as the API checks them: counts, sizes and ages are finite and not negative, and a
    # prediction is for some time after publishing
    if not np.isfinite(x) or x < 0 or (name == "age_days" and x == 0):
        kind = "positive" if name == "age_days" else "non-negative"
        raise ValueError(f"{name}: {text!r} must be a {kind} finite number")
    return x


def _parse_cell(name: str, value: Any) -> Any:
    if value is None or (isinstance(value, float) and np.isnan(value)) or value == "":
        return None
    if name in _LIST_FIELDS:
        items = [v.strip() for v in str(value).replace(";", "|").split("|") if v.strip()]
        return [_number(name, v) for v in items] if name in _FLOAT_LIST_FIELDS else items
    if name in ("caption", "hd", "is_short", "history_as_of_publish"):
        if isinstance(value, (bool, int, float, np.integer, np.floating)):
            return bool(value)  # a column with blanks is read as float: 1.0 / 0.0
        text = str(value).strip().lower()
        if name == "hd" and text in ("hd", "sd"):  # the API's own definition values
            return text == "hd"
        if text in _TRUE or text in _FALSE:
            return text in _TRUE
        raise ValueError(f"{name}: {value!r} is not yes/no (use 1/0, true/false or yes/no)")
    if name in ("published_at", "as_of"):
        text = str(value).strip()
        # a bare number would be read as nanoseconds since 1970: say so instead
        if (
            isinstance(value, (int, float, np.integer, np.floating))
            or text.replace(".", "", 1).isdigit()
        ):
            raise ValueError(f"{name}: {value!r} is a number; give a date like 2025-03-01T18:00")
        try:
            return pd.Timestamp(text).to_pydatetime()
        except ValueError:
            raise ValueError(f"{name}: {value!r} is not a date") from None
    if name in ("title", "description", "category_id", "thumbnail_path", "language"):
        text = str(value)
        return text[:-2] if name == "category_id" and text.endswith(".0") else text
    return _number(name, str(value))


def read_videos_csv(path: str | Path) -> list[VideoInput]:
    """``VideoInput``s from a CSV file (see :func:`videos_from_frame`), every cell as text:
    "NA" or "None" is a title, not a missing value, and ids keep their leading zeros. A
    relative ``thumbnail_path`` is relative to the CSV's folder."""
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ValueError(f"can't read {path} as a UTF-8 CSV file: {exc}") from exc
    if df.empty:
        raise ValueError(f"{path} has no rows")
    return videos_from_frame(df, base_dir=Path(path).parent)


def videos_from_frame(df: pd.DataFrame, base_dir: str | Path | None = None) -> list[VideoInput]:
    """Build ``VideoInput``s from a table whose columns are ``VideoInput`` field names.

    List columns (``tags``, ``recent_video_views``) use ``|`` or ``;`` as separators. A
    relative ``thumbnail_path`` is looked up in ``base_dir`` (the CSV's folder), and one that
    isn't there is an error: it would quietly predict as if there were no thumbnail.
    """
    if "title" not in df:
        raise ValueError("the CSV needs at least a 'title' column")
    names = {f.name for f in fields(VideoInput)}
    unknown = sorted(set(df.columns) - names)
    if unknown:
        expected = ", ".join(sorted(names))
        raise ValueError(f"unknown columns: {', '.join(unknown)} (expected some of: {expected})")
    videos = []
    for row, record in enumerate(df.to_dict(orient="records"), start=2):  # 1 is the header
        try:
            kwargs = {k: _parse_cell(k, v) for k, v in record.items()}
        except ValueError as exc:
            raise ValueError(f"row {row}: {exc}") from None
        if not str(kwargs.get("title") or "").strip():
            raise ValueError(f"row {row} has no title")
        thumb = kwargs.get("thumbnail_path")
        if thumb:
            path = Path(thumb).expanduser()
            if not path.is_absolute() and base_dir is not None:
                path = Path(base_dir) / path
            if not path.is_file():
                raise ValueError(f"row {row}: thumbnail_path {thumb!r} not found")
            kwargs["thumbnail_path"] = str(path)
        videos.append(VideoInput(**{k: v for k, v in kwargs.items() if v is not None}))
    return videos


def predict_table(
    predictor: Predictor, df: pd.DataFrame, base_dir: str | Path | None = None
) -> pd.DataFrame:
    preds = predictor.predict(videos_from_frame(df, base_dir=base_dir))
    return df.assign(
        pred_low=[round(p.low) for p in preds],
        pred_median=[round(p.median) for p in preds],
        pred_high=[round(p.high) for p in preds],
    )
