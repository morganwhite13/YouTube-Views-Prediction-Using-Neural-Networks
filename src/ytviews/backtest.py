"""Rolling-origin backtest: evaluate at several points in time instead of one split.

A single time split answers "how well would this have worked at one moment". The backtest
repeats it: train on everything published before cutoff k, test on the slice up to cutoff k+1,
for several cutoffs. Stable errors across folds mean the model isn't relying on a lucky split;
errors that grow over time point to drift.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pandas as pd

from .baselines import ChannelHeuristic
from .evaluate import regression_metrics
from .features import FeatureBuilder, add_channel_history, log_views
from .pipeline import _choose_blend_weight, _fit_gbm, _fit_regressor, _lightgbm_available
from .train import BlendedRegressor, TrainConfig


def _up_to(df: pd.DataFrame, published: pd.Series, edge, fraction: float) -> np.ndarray:
    """Rows of the videos before a fold edge: those published before it, then videos published
    exactly at it (in id order) while the rows so far are under ``fraction`` of all rows. With
    distinct publish times that is everything up to the edge; with ties (date-only imports) a
    whole day no longer lands on one side and leaves a fold empty or lopsided."""
    mask = (published < edge).to_numpy().copy()
    target, count = fraction * len(df), int(mask.sum())
    tied = df.loc[published == edge, "video_id"]
    for vid, n in tied.value_counts().sort_index().items():
        if count >= target:
            break
        mask |= (df["video_id"] == vid).to_numpy()
        count += int(n)
    return mask


def backtest(
    df: pd.DataFrame,
    *,
    folds: int = 4,
    start: float = 0.5,
    text_encoder: str = "auto",
    image_encoder: str = "auto",
    config: TrainConfig | None = None,
    blend_weight: float | None = None,
    log: Callable[[str], None] = print,
) -> pd.DataFrame:
    """One row per (fold, model) with metrics; fold k trains on the first
    ``start + k * step`` fraction of videos (by publish date) and tests on the next ``step``.

    The blend is made as the shipped model makes it: its weight and range are chosen on an
    inner split of each fold's training data (``blend_weight`` fixes the weight instead), and
    both learners use the config's settings.

    Training rows are every snapshot of the videos published before the cutoff, including
    ones fetched later: a collection that started recently has almost nothing fetched before
    older cutoffs. Those later snapshots are views at older ages, which a model trained at the
    cutoff could not have seen, so the folds can be slightly optimistic."""
    config = replace(config or TrainConfig(), ensemble=(config.ensemble if config else 2))
    df = add_channel_history(df).reset_index(drop=True)
    published = df.groupby("video_id")["published_at"].transform("min")
    fractions = np.linspace(start, 1.0, folds + 1)
    edges = published.quantile(fractions).to_list()
    before = [_up_to(df, published, e, f) for e, f in zip(edges, fractions, strict=True)]
    gbm_ok = _lightgbm_available()
    rows = []
    for k in range(folds):
        lo, hi = edges[k], edges[k + 1]
        train = df[before[k]].reset_index(drop=True)
        test = df[before[k + 1] & ~before[k]].reset_index(drop=True)
        if len(test) < 10 or train["video_id"].nunique() < 30:
            log(f"fold {k + 1}: skipped (too little data)")
            continue
        log(f"fold {k + 1}/{folds}: train up to {lo.date()} ({len(train)} rows), "
            f"test to {hi.date()} ({len(test)} rows)")  # fmt: skip
        features = FeatureBuilder(text_encoder=text_encoder, image_encoder=image_encoder)
        features.fit(train)
        x_test, y_test = features.transform(test), log_views(test["views"].to_numpy())
        nn = _fit_regressor(train, features, config, None, 0.3)
        preds = {"neural net": nn.predict(x_test)}
        if gbm_ok:
            gbm = _fit_gbm(train, features, config.seed, 0.3, config.augmented_weight)
            preds["lightgbm"] = gbm.predict(features.flat(x_test, one_hot=False))
            # the blend as the shipped model makes it: weight chosen on an inner split of this
            # fold's training data, LightGBM extended below its youngest training age
            weight = blend_weight
            if weight is None:
                weight, *_ = _choose_blend_weight(
                    train, "time", features, config, lambda _: None, 0.3
                )
            blend = BlendedRegressor(nn, gbm, features, weight, age_floor=features.age_floor)
            preds["blend"] = blend.predict(x_test)
            log(f"fold {k + 1}: blend weight {weight:.0%} network")
        heuristic = ChannelHeuristic().fit(train, None, log_views(train["views"].to_numpy()))
        preds["channel heuristic"] = heuristic.predict(test, None)
        for name, pred in preds.items():
            m = regression_metrics(y_test, pred)
            rows.append({"fold": k + 1, "test_until": str(hi.date()), "model": name,
                         "n_test": len(test)} | m)  # fmt: skip
    return pd.DataFrame(rows)


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """Mean and spread of the key metrics per model across folds."""
    g = results.groupby("model")
    out = pd.DataFrame(
        {
            "folds": g["fold"].nunique(),
            "mae_log_mean": g["mae_log"].mean(),
            "mae_log_std": g["mae_log"].std(),
            "within_2x_mean": g["within_2x"].mean(),
            "median_factor_error": g["median_factor_error"].mean(),
        }
    )
    return out.sort_values("mae_log_mean")
