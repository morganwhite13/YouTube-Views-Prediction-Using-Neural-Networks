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

MIN_FOLD_TEST_VIDEOS = 10  # test videos a fold needs to count in the summary


def _up_to(df: pd.DataFrame, published: pd.Series, edge, fraction: float) -> np.ndarray:
    """Rows of the videos before a fold edge: those published before it, then videos published
    exactly at it (in id order) while the videos so far are under ``fraction`` of all videos.
    With distinct publish times that is everything up to the edge; with ties (date-only
    imports) a whole day no longer lands on one side and leaves a fold empty or lopsided.
    Videos, not rows: a video refreshed many times would otherwise count many times over."""
    mask = (published < edge).to_numpy().copy()
    target = fraction * df["video_id"].nunique()
    count = df.loc[mask, "video_id"].nunique()
    for vid in np.sort(df.loc[published == edge, "video_id"].unique()):
        if count >= target:
            break
        mask |= (df["video_id"] == vid).to_numpy()
        count += 1
    return mask


def fold_edges(df: pd.DataFrame, folds: int, start: float) -> tuple[list, list[np.ndarray]]:
    """The fold edges (publish times) and, per edge, the rows of the videos before it: the
    first ``start``, ``start + step``, ... of the videos by publish date."""
    published = df.groupby("video_id")["published_at"].transform("min")
    fractions = np.linspace(start, 1.0, folds + 1)
    # one value per video: by rows, the edges would follow how often videos were refreshed
    # (on the README data "the first 50%" was 57% of the videos, and test folds held 416 to
    # 203 videos)
    edges = published.groupby(df["video_id"]).first().quantile(fractions).to_list()
    return edges, [_up_to(df, published, e, f) for e, f in zip(edges, fractions, strict=True)]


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
    cutoff could not have seen, so the folds can be optimistic. Measured on the README data:
    training only on snapshots fetched by each test window's end (half the rows) moved the
    blend's mean error from 0.556 to 0.559 and the network's from 0.569 to 0.571, within the
    fold-to-fold noise. The channel features (history, average views, video count) are built
    once from the whole frame, so they too come from the newest channel fetch, not one taken
    at the cutoff; that measurement kept them as they are, so it doesn't cover them."""
    config = replace(config or TrainConfig(), ensemble=(config.ensemble if config else 2))
    df = add_channel_history(df).reset_index(drop=True)
    edges, before = fold_edges(df, folds, start)
    gbm_ok = _lightgbm_available()
    rows = []
    for k in range(folds):
        lo, hi = edges[k], edges[k + 1]
        train = df[before[k]].reset_index(drop=True)
        test = df[before[k + 1] & ~before[k]].reset_index(drop=True)
        # videos, not rows: two videos refreshed many times would pass a row count, and their
        # error would weigh in the summary as much as a fold of hundreds
        if test["video_id"].nunique() < MIN_FOLD_TEST_VIDEOS or train["video_id"].nunique() < 30:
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
        # each test video once (its newest snapshot), as the training run's monitor reference:
        # folds differ in how often their videos were refreshed, and at which ages, which
        # moves the all-snapshot error without any drift
        newest = (test.reset_index().sort_values("fetched_at")
                  .drop_duplicates("video_id", keep="last")["index"].to_numpy())  # fmt: skip
        for name, pred in preds.items():
            m = regression_metrics(y_test, pred)
            once = float(np.abs(np.asarray(pred)[newest] - y_test[newest]).mean())
            rows.append({"fold": k + 1, "test_until": str(hi.date()), "model": name,
                         "n_test": len(test), "n_test_videos": len(newest)} | m
                        | {"mae_log_newest": once})  # fmt: skip
    return pd.DataFrame(rows)


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """Mean and spread of the key metrics per model across folds."""
    g = results.groupby("model")
    out = pd.DataFrame(
        {
            "folds": g["fold"].nunique(),
            "mae_log_mean": g["mae_log"].mean(),
            "mae_log_std": g["mae_log"].std(),
            # once per video (newest snapshot): the per-fold trend to read for drift
            **(
                {"mae_log_newest_mean": g["mae_log_newest"].mean()}
                if "mae_log_newest" in results
                else {}
            ),  # fmt: skip
            "within_2x_mean": g["within_2x"].mean(),
            "median_factor_error": g["median_factor_error"].mean(),
        }
    )
    return out.sort_values("mae_log_mean")
