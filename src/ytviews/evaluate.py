"""Train/test splits, metrics and permutation importance."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupShuffleSplit

from .features import FEATURE_GROUPS, NUMERIC_FEATURES

SPLITS = ("time", "channel", "random")
NN_ONLY_NAME = "neural net only"  # the network alone, reported for blended models
OURS_NAME = "ytviews (ours)"  # the shipped model: network, blended with LightGBM when available


def split_groups(df: pd.DataFrame, strategy: str) -> np.ndarray:
    """What a split (or an early-stopping split inside training) holds out whole: channels for
    a channel split, else videos. A video without a channel id (an old import) is its own
    group: sklearn can't sort a mix of ids and None."""
    groups = df["channel_id"] if strategy == "channel" else df["video_id"]
    groups = groups.astype(object).where(groups.notna(), "video:" + df["video_id"].astype(str))
    return groups.astype(str).to_numpy()


def split_frame(
    df: pd.DataFrame, strategy: str = "time", test_size: float = 0.2, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Return (train_idx, test_idx) positional indices.

    * ``time``    - train on older uploads, test on the newest ones (closest to real use).
    * ``channel`` - test channels are never seen in training (hardest; new creators).
    * ``random``  - random videos (v1's setup; optimistic because channels leak across splits).

    All strategies keep every snapshot of a video on the same side of the split.
    """
    if strategy == "time":
        published = df.groupby("video_id")["published_at"].transform("min")
        cutoff = published.quantile(1 - test_size)
        test = (published > cutoff).to_numpy().copy()
        tied = (published == cutoff).to_numpy()
        tied_videos = pd.unique(df["video_id"][tied])
        if len(tied_videos) > 1:  # many videos at the cutoff time (e.g. dates without times):
            # split them by id to reach the test share, instead of all going to training
            target = round(test_size * len(df))
            ids = df["video_id"].to_numpy()
            for vid in sorted(tied_videos, key=str, reverse=True):
                if test.sum() >= target:
                    break
                test |= ids == vid
        return np.flatnonzero(~test), np.flatnonzero(test)
    if strategy in ("channel", "random"):
        groups = split_groups(df, strategy)
        if len(set(groups)) < 2:  # nothing to hold out; callers fall back on an empty side
            return np.arange(len(df)), np.array([], dtype=int)
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        tr, te = next(splitter.split(df, groups=groups))
        return np.asarray(tr), np.asarray(te)
    raise ValueError(f"unknown split {strategy!r}; choose from {SPLITS}")


def regression_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, interval: tuple[np.ndarray, np.ndarray] | None = None
) -> dict[str, float]:
    """Metrics on the log1p(views) scale plus a few human-readable ones.

    The factor metrics (``median_factor_error``, ``within_2x``, ``within_10x``) are ratios of
    count + 1, as the log1p scale gives them: the same as the count's own ratio for views in
    the hundreds or more, looser for small counts (1 vs 3 comments reads as 2x, not 3x).
    """
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true
    ss_res = float((err**2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    ratio = np.exp(np.abs(err))  # e.g. 2.0 = off by a factor of two
    out = {
        "mae_log": float(np.abs(err).mean()),
        "rmse_log": float(np.sqrt((err**2).mean())),
        # undefined for a constant target (one test row, an all-zero count): not 1 - SSE
        "r2_log": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        # [0], not .statistic: that needs scipy 1.10, and scipy comes unpinned via sklearn
        "spearman": float(spearmanr(y_true, y_pred)[0])
        if len(y_true) > 2 and np.ptp(y_pred) > 0
        else float("nan"),
        "median_factor_error": float(np.median(ratio)),
        "within_2x": float((ratio <= 2.0).mean()),
        "within_10x": float((ratio <= 10.0).mean()),
    }
    if interval is not None:
        lo, hi = interval
        out["interval_coverage"] = float(((y_true >= lo) & (y_true <= hi)).mean())
        out["interval_width_factor"] = float(np.median(np.exp(hi - lo)))
    return out


EMBED_GROUP_NAMES = {
    "title": "title text",
    "description": "description text",
    "thumbnail": "thumbnail",
}


def input_groups(inputs: dict[str, np.ndarray]) -> dict[str, tuple[str, list[int] | None]]:
    """Human-readable feature groups -> (input key, numeric column indices or None=all)."""
    groups: dict[str, tuple[str, list[int] | None]] = {
        EMBED_GROUP_NAMES.get(k, k): (k, None) for k in inputs if k not in ("numeric", "category")
    }
    groups["category"] = ("category", None)
    for name, cols in FEATURE_GROUPS.items():
        groups[name] = ("numeric", [NUMERIC_FEATURES.index(c) for c in cols])
    return groups


def permutation_importance(
    predict: Callable[[dict[str, np.ndarray]], np.ndarray],
    inputs: dict[str, np.ndarray],
    y: np.ndarray,
    repeats: int = 3,
    seed: int = 0,
) -> dict[str, float]:
    """Increase in log-scale MAE when a feature group is shuffled across rows."""
    rng = np.random.default_rng(seed)
    base = float(np.abs(predict(inputs) - y).mean())
    groups = input_groups(inputs)

    scores: dict[str, float] = {}
    for name, (key, cols) in groups.items():
        deltas = []
        for _ in range(repeats):
            perm = rng.permutation(len(y))
            shuffled = dict(inputs)
            if cols is None:
                shuffled[key] = inputs[key][perm]
            else:
                arr = inputs[key].copy()
                arr[:, cols] = arr[perm][:, cols]
                shuffled[key] = arr
            deltas.append(float(np.abs(predict(shuffled) - y).mean()) - base)
        scores[name] = float(np.mean(deltas))
    return dict(sorted(scores.items(), key=lambda kv: -kv[1]))
