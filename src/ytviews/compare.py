"""Compare two models on the same videos, fairly, and decide whether a retrain is better.

Two uses:

* ``ytviews compare-models A B`` scores two saved models on videos published after both were
  trained, so neither has seen them.
* ``ytviews update`` trains a candidate when the current model drifts, and promotes it only if
  it is not worse. That check uses the candidate's held-out test videos, restricted to the ones
  the current model never saw either.

Either way the verdict comes from a paired bootstrap over videos: both models predict the same
videos, so the difference in their errors is far less noisy than either error alone.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .features import add_channel_history, log_views
from .predictor import Predictor

MIN_VIDEOS = 30  # fewer than this and the comparison says too little to act on
# Resampling channels needs a few of them: with 2 a resample is one of 3 means, and with 1
# every resample is the whole sample, an interval of one point. Below this, no interval.
MIN_CHANNELS = 5
# With no interval (too few channels), the gate goes by the point estimate: a candidate this
# much worse than the current model on enough shared videos is not promoted.
POINT_MARGIN = 0.05


@dataclass
class Comparison:
    name_a: str
    name_b: str
    n: int
    mae_a: float  # mean absolute error of log views
    mae_b: float
    ci_low: float  # 95% interval of mae_b - mae_a (negative = B is better)
    ci_high: float
    note: str = ""  # e.g. why the comparison isn't a fair one
    b_finite: bool = True  # every prediction of B is a number (checked even when n is 0)
    comparable: bool = True  # False: not like for like (the gate can't decide on it)

    @property
    def diff(self) -> float:
        return self.mae_b - self.mae_a

    @property
    def verdict(self) -> str:
        if self.n and not (np.isfinite(self.mae_a) and np.isfinite(self.mae_b)):
            return "could not be scored (some predictions are missing or not finite)"
        if self.n < MIN_VIDEOS:
            return f"too few shared videos ({self.n}) to tell them apart"
        if not (np.isfinite(self.ci_low) and np.isfinite(self.ci_high)):
            return f"too few channels to tell them apart (fewer than {MIN_CHANNELS})"
        if self.ci_high < 0:
            return f"{self.name_b} is better"
        if self.ci_low > 0:
            return f"{self.name_a} is better"
        return "no significant difference"

    def as_dict(self) -> dict:
        return json_safe({
            "a": self.name_a, "b": self.name_b, "videos": self.n, "mae_log_a": self.mae_a,
            "mae_log_b": self.mae_b, "difference": self.diff,
            "ci95": [self.ci_low, self.ci_high], "verdict": self.verdict, "note": self.note,
        })  # fmt: skip


def json_safe(x):
    """``x`` with NaN and infinite floats as None: JSON has neither, and strict parsers (jq,
    JSON.parse) reject the bare ``NaN`` that :func:`json.dumps` writes."""
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, dict):
        return {k: json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    return x


def paired_comparison(
    y: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    name_a: str = "A",
    name_b: str = "B",
    n_boot: int = 2000,
    seed: int = 0,
    groups: np.ndarray | None = None,
) -> Comparison:
    """Compare log-scale predictions of two models on the same targets ``y`` (log views).

    ``groups`` (e.g. channel ids): resample whole groups, not single videos. One channel's
    videos share their errors, so resampling videos makes the interval too narrow: on the
    README data two models differing only by seed came out "significantly" different
    (interval 0.0008 to 0.0114) where resampling channels finds no difference (-0.0054 to
    0.0186).
    """
    err_a, err_b = np.abs(np.asarray(pred_a) - y), np.abs(np.asarray(pred_b) - y)
    n = len(y)
    if n == 0:
        return Comparison(name_a, name_b, 0, np.nan, np.nan, np.nan, np.nan)
    d = err_b - err_a
    rng = np.random.default_rng(seed)
    if groups is not None:
        codes, _ = pd.factorize(pd.Series(groups).fillna(""))  # no channel: one group
        sums, counts = np.bincount(codes, d), np.bincount(codes)
        k = len(counts)
        if k < MIN_CHANNELS:  # videos of one channel share their errors: resampling them
            # instead would make the interval too narrow (see above)
            return Comparison(
                name_a,
                name_b,
                n,
                float(err_a.mean()),
                float(err_b.mean()),
                np.nan,
                np.nan,
                f"{k} channel(s): too few for an interval",
            )
        boot = np.concatenate([
            sums[p].sum(axis=1) / counts[p].sum(axis=1)  # the mean over the videos drawn
            for p in (rng.integers(0, k, size=(min(4096, n_boot - i), k))
                      for i in range(0, n_boot, 4096))
        ])  # fmt: skip
        low, high = np.quantile(boot, [0.025, 0.975])
        return Comparison(
            name_a, name_b, n, float(err_a.mean()), float(err_b.mean()), float(low), float(high)
        )
    # in chunks: all n_boot resamples at once is n_boot x n x 8 bytes, twice (1.6 GB at 50k)
    chunk = max(1, min(n_boot, 2_000_000 // n))
    boot = np.concatenate([d[rng.integers(0, n, size=(min(chunk, n_boot - i), n))].mean(axis=1)
                           for i in range(0, n_boot, chunk)])  # fmt: skip
    low, high = np.quantile(boot, [0.025, 0.975])
    return Comparison(
        name_a, name_b, n, float(err_a.mean()), float(err_b.mean()), float(low), float(high)
    )


def _created_at(p: Predictor) -> pd.Timestamp:
    if not p.meta.get("created_at"):  # every saved model has one, unless edited by hand
        raise ValueError("the model's meta.json has no created_at, so the videos it can't "
                         "have trained on are unknown; retrain it")  # fmt: skip
    t = pd.Timestamp(p.meta["created_at"])
    return t if t.tzinfo else t.tz_localize("UTC")


def _unseen(df: pd.DataFrame, after: pd.Timestamp) -> pd.Series:
    """Rows of videos published, and first fetched, after ``after``: no model trained by then
    can have seen any snapshot of them."""
    first_seen = df.groupby("video_id")["fetched_at"].transform("min")
    return (df["published_at"] > after) & (first_seen > after)


def compare_models(
    a: Predictor,
    b: Predictor,
    df: pd.DataFrame,
    since: pd.Timestamp | str | None = None,
    names: tuple[str, str] = ("A", "B"),
) -> Comparison:
    """Score both models on the latest snapshot of videos neither could have trained on."""
    for p in (a, b):
        if p.target != "views":
            raise ValueError(f"this needs views models; one predicts {p.target}")
    both_trained = max(_created_at(a), _created_at(b))
    df = add_channel_history(df)
    keep = _unseen(df, both_trained)
    note = ""
    if since is not None:
        since = pd.Timestamp(since)
        since = since if since.tzinfo else since.tz_localize("UTC")
        keep = df["published_at"] > since
        if since < both_trained:
            note = "includes videos one of the models may have trained on"
    latest = df[keep].sort_values("fetched_at").drop_duplicates("video_id", keep="last")
    latest = latest.reset_index(drop=True)
    if latest.empty:
        return Comparison(*names, 0, np.nan, np.nan, np.nan, np.nan, note)
    mid_a, mid_b = a.regressor.quantiles.index(0.5), b.regressor.quantiles.index(0.5)
    pred_a = np.log1p(a.predict_frame(latest))[:, mid_a]
    pred_b = np.log1p(b.predict_frame(latest))[:, mid_b]
    out = paired_comparison(log_views(latest["views"].to_numpy()), pred_a, pred_b, *names,
                            groups=latest["channel_id"].to_numpy())  # fmt: skip
    out.note = note
    return out


def gate_candidate(current: Predictor, candidate_dir: str | Path, df: pd.DataFrame) -> Comparison:
    """Compare the current model with a freshly trained candidate before replacing it.

    The candidate's saved model has been refit on everything, so it is judged by its held-out
    test predictions (``test_predictions.csv``, made before the refit), on the test videos the
    current model never saw. Name order: ("current", "candidate").

    Those predictions are the train-split model's, which under a time split trained on less
    data than the candidate that is saved. Replayed on the README store (current trained as
    of 16 Dec, candidate as of 23 Dec): the gate promoted (0.526 vs 0.534 on 57 shared
    videos), and on the 49 later uploads neither saw the two refits were level (0.432 vs
    0.417). The gate only declines a candidate that is clearly worse, which leaves room for
    that handicap.
    """
    names = ("current", "candidate")
    held_out = pd.read_csv(Path(candidate_dir) / "test_predictions.csv")
    if "fetched_at" not in held_out or "pred_median" not in held_out:
        return Comparison(
            *names, 0, np.nan, np.nan, np.nan, np.nan, "no held-out predictions", b_finite=False
        )
    held_out["fetched_at"] = pd.to_datetime(held_out["fetched_at"], utc=True, format="ISO8601")
    df = add_channel_history(df)
    df = df[_unseen(df, _created_at(current))]
    rows = df.merge(
        held_out[["video_id", "fetched_at", "pred_median"]], on=["video_id", "fetched_at"]
    )
    rows = rows.sort_values("fetched_at").drop_duplicates("video_id", keep="last")
    rows = rows.reset_index(drop=True)
    finite = bool(np.isfinite(held_out["pred_median"].to_numpy(dtype=float)).all())
    if rows.empty:  # nothing shared to compare on, but a diverged candidate still shows
        return Comparison(*names, 0, np.nan, np.nan, np.nan, np.nan, b_finite=finite)
    mid = current.regressor.quantiles.index(0.5)
    pred_current = np.log1p(current.predict_frame(rows))[:, mid]
    # saved unclipped; the current model's are clipped at 0 views, as every prediction is
    pred_candidate = np.log1p(rows["pred_median"].to_numpy(float).clip(min=0))
    y = log_views(rows["views"].to_numpy())
    # A few videos the current model can't score don't void the comparison (one NaN made its
    # MAE NaN, and the candidate was promoted untested); most of them failing still does.
    ok = np.isfinite(pred_current)
    dropped = int((~ok).sum())
    if dropped and ok.mean() >= 0.5:
        y, pred_current, pred_candidate = y[ok], pred_current[ok], pred_candidate[ok]
        groups = rows["channel_id"].to_numpy()[ok]
    else:
        groups, dropped = rows["channel_id"].to_numpy(), 0
    out = paired_comparison(y, pred_current, pred_candidate, *names, groups=groups)
    out.b_finite = finite
    notes = [out.note]
    if dropped:
        notes.append(f"{dropped} videos the current model could not score were left out")
    split = _split_of(candidate_dir)
    if split not in (None, "time"):
        out.comparable = False
        notes.append(_SPLIT_NOTES.get(split, f"the candidate was trained with a {split} split")
                     + ": the comparison is not like for like, so it doesn't decide")  # fmt: skip
    out.note = " ".join(filter(None, notes))
    return out


_SPLIT_NOTES = {
    # its training rows include other new videos of the same channels and weeks: flattering
    "random": "the candidate was trained with a random split, so it saw videos from the same "
    "channels and weeks as the ones it is scored on",
    # scored on channels it never saw, against a model that trained on their older videos
    "channel": "the candidate was trained with a channel split, so it is scored on channels it "
    "never saw while the current model trained on their older videos",
}


def _split_of(model_dir: str | Path) -> str | None:
    try:
        return json.loads((Path(model_dir) / "meta.json").read_text(encoding="utf-8")).get("split")
    except (OSError, ValueError, AttributeError):
        return None


def should_promote(result: Comparison) -> bool:
    """Replace the current model unless the candidate is clearly worse on shared videos:
    its interval above zero, or, with too few channels for an interval, its error more than
    :data:`POINT_MARGIN` above the current model's. A comparison that is not like for like
    (a candidate trained with a non-time split) decides nothing: the candidate is promoted,
    as when there is nothing to compare on.

    A candidate whose error can't be measured (NaN predictions, e.g. training diverged) is
    never promoted: NaN compares False, which would otherwise read as "not clearly worse".
    A measurable candidate always replaces a current model whose error can't be measured.
    """
    if not result.b_finite or (result.n and not np.isfinite(result.mae_b)):
        return False
    if result.n and not np.isfinite(result.mae_a):
        return True
    if not getattr(result, "comparable", True):
        return True  # not like for like: the fresher model, as with nothing to compare on
    if result.n < MIN_VIDEOS:
        return True
    if not np.isfinite(result.ci_low):  # too few channels for an interval: the point estimate
        return bool(result.mae_b <= result.mae_a * (1 + POINT_MARGIN))
    return not result.ci_low > 0
