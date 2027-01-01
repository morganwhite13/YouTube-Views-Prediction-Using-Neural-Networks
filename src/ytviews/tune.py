"""Hyperparameter search for the neural network.

Random search, scored on an *inner* validation split carved out of the training portion: the
outer test set that ``ytviews train`` reports on is never looked at, so tuning cannot leak
into the headline metrics. Trial 0 is always the current defaults, so the result can only
improve on them (on the inner split).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .evaluate import split_frame, split_groups
from .features import (
    FeatureBuilder,
    add_channel_history,
    drop_channel_context,
    drop_thumbnails,
    log_views,
)
from .train import NeuralRegressor, TrainConfig

SEARCH_SPACE: dict[str, Callable[[np.random.Generator], Any]] = {
    "lr": lambda r: float(10 ** r.uniform(-3.7, -2.5)),
    "weight_decay": lambda r: float(10 ** r.uniform(-3.5, -1.0)),
    "hidden": lambda r: int(r.choice([32, 64, 96, 128])),
    "dropout": lambda r: float(r.uniform(0.05, 0.4)),
    "embed_dropout": lambda r: float(r.uniform(0.2, 0.7)),
    "augmented_weight": lambda r: float(r.uniform(0.1, 0.6)),
    "batch_size": lambda r: int(r.choice([64, 128, 256])),
}


MIN_TUNE_VIDEOS = 10  # inner-validation videos needed to rank configurations


def sample_config(base: TrainConfig, rng: np.random.Generator) -> TrainConfig:
    return replace(base, **{k: f(rng) for k, f in SEARCH_SPACE.items()})


# Reviewed and measured (round 107), not changed:
# - The backtest's folds test on videos this tuning scored on. On the README data the
#   backtest with untuned defaults gave blend 0.559 / network 0.569 against 0.556 / 0.569
#   tuned: the selection hardly flatters it.
# - Trials are scored on the same inner split `_choose_blend_weight` calibrates the blend's
#   range on, which could make that range too narrow; the README model's range covers 88%
#   of test videos against an 80% target, so it doesn't show there.
# - Trials score the network alone, but `augmented_weight` also weights the blend's
#   LightGBM; scoring the full blend per trial would cost a LightGBM fit and a weight search
#   each time.


def tune(
    df: pd.DataFrame,
    *,
    n_trials: int = 20,
    split: str = "time",
    test_size: float = 0.2,
    text_encoder: str = "auto",
    image_encoder: str = "auto",
    base: TrainConfig | None = None,
    ensemble: int = 2,
    seed: int = 0,
    log: Callable[[str], None] = print,
) -> tuple[TrainConfig, pd.DataFrame]:
    final_ensemble = (base or TrainConfig()).ensemble  # trials use a small ensemble
    base = replace(base or TrainConfig(), ensemble=ensemble)
    if n_trials < 1:
        raise ValueError("n_trials must be at least 1")
    df = add_channel_history(df).reset_index(drop=True)
    # the outer test set is never used; it must match `train --test-size`, or tuning would
    # score on rows that training later tests on
    outer_train, _ = split_frame(df, split, test_size=test_size, seed=base.seed)
    train = df.iloc[outer_train].reset_index(drop=True)
    itr, iva = split_frame(train, split, test_size=0.2, seed=base.seed)
    if len(iva) == 0 or len(itr) == 0:
        raise ValueError(f"Too little data for a '{split}' inner validation split to tune on")
    inner, val = train.iloc[itr].reset_index(drop=True), train.iloc[iva].reset_index(drop=True)
    # configs ranked on a handful of rows are ranked by noise (as the blend weight, which
    # needs as many); trials stop early on held-out channels, so a channel split needs two
    n_val = int(val["video_id"].nunique())
    if n_val < MIN_TUNE_VIDEOS:
        raise ValueError(f"only {n_val} videos to score configurations on (at least "
                         f"{MIN_TUNE_VIDEOS} needed); collect more data before tuning")  # fmt: skip
    if split == "channel" and len(set(split_groups(inner, split))) < 2:
        raise ValueError("a channel split needs at least two channels to train each trial on; "
                         "collect more channels or tune with --split time")  # fmt: skip
    log(f"Tuning on {len(inner)} rows, scoring on {len(val)} inner-validation rows")

    features = FeatureBuilder(text_encoder=text_encoder, image_encoder=image_encoder).fit(inner)
    aug = drop_channel_context(inner, 0.3, seed=base.seed)
    aug = drop_thumbnails(aug, seed=base.seed, enabled=features.uses_thumbnails)
    x_aug, y_aug = features.transform(aug), log_views(aug["views"].to_numpy())
    augmented = aug["_augmented"].eq(True).to_numpy() if "_augmented" in aug else None
    x_val, y_val = features.transform(val), log_views(val["views"].to_numpy())

    rng = np.random.default_rng(seed)
    rows = []
    for trial in range(n_trials):
        cfg = base if trial == 0 else sample_config(base, rng)
        reg = NeuralRegressor(
            cfg, features.n_numeric, features.embed_dims, features.n_categories, features.age_stats
        )
        # held-out channels for a channel split, as training's members (pipeline._fit_regressor)
        try:
            reg.fit(x_aug, y_aug, groups=split_groups(aug, split), augmented=augmented)
            q = reg.predict_quantiles(x_val)
            mae = float(np.abs(q[:, reg.quantiles.index(0.5)] - y_val).mean())
            coverage = float(((y_val >= q[:, 0]) & (y_val <= q[:, -1])).mean())
        except ValueError as exc:  # diverged (no finite loss): a failed trial, not a failed search
            log(f"  trial {trial:>2}: failed ({exc})")
            mae, coverage = float("inf"), float("nan")
        if not np.isfinite(mae):
            mae = float("inf")
        rows.append({"trial": trial, "val_mae": mae, "val_coverage": coverage}
                    | {k: getattr(cfg, k) for k in SEARCH_SPACE})  # fmt: skip
        best = min(r["val_mae"] for r in rows)
        log(f"  trial {trial:>2}: val MAE {mae:.3f}  (best {best:.3f})")

    trials = pd.DataFrame(rows).sort_values("val_mae").reset_index(drop=True)
    if not np.isfinite(trials["val_mae"].iloc[0]):
        raise ValueError("every trial failed (training diverged); nothing to choose from")
    best_params = {k: trials.iloc[0][k] for k in SEARCH_SPACE}
    best_cfg = replace(
        base,
        # cast by the field's declared kind (the defaults'), not the base's value: a base read
        # from JSON may hold `"weight_decay": 0`, and int() would truncate a tuned 0.003 to 0
        **{k: type(getattr(TrainConfig(), k))(v) for k, v in best_params.items()},
        ensemble=final_ensemble,
    )
    return best_cfg, trials


def save_config(cfg: TrainConfig, path: str | Path, **tuned_with: Any) -> None:
    """Write the config; ``tuned_with`` (split, test_size) is recorded so `train` can warn if
    it is used with a different test set."""
    tuned_with = {k: v for k, v in tuned_with.items() if v is not None}  # e.g. no test_from
    data = cfg.to_dict() | ({"tuned_with": tuned_with} if tuned_with else {})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")


def tuned_mismatch(tuned: dict, now: dict) -> str | None:
    """What differs between how a config was tuned (``tuned_with``) and a training run now,
    as "key=then (now x)", or None. Only keys both record are compared.

    With a channel or random split, more data (``videos``) reshuffles the whole partition, so
    rows the tuning scored on can land in the test set; a time split's test set stays the
    newest videos, which tuning never trained on, so its video count isn't compared.
    """
    now = dict(now)
    differ = {}
    # the test set's first publish time: older videos collected since (a new channel's back
    # catalogue) move a time split's cutoff back into the rows tuning scored on
    test_from = now.pop("test_from", None)
    tied = now.pop("test_tied", None)
    if test_from is not None and tuned.get("test_from") is not None:
        if pd.Timestamp(test_from) < pd.Timestamp(tuned["test_from"]):
            differ["test_from"] = (tuned["test_from"], test_from)
        # videos published at the cutoff itself are split by id: more of them in the test set
        # now are ones tuning had (newest first, so in its inner validation)
        elif (pd.Timestamp(test_from) == pd.Timestamp(tuned["test_from"]) and tied is not None
              and tuned.get("test_tied") is not None and tied > tuned["test_tied"]):  # fmt: skip
            differ["test_tied"] = (tuned["test_tied"], tied)
    if now.get("split") == "time":
        now.pop("split_seed", None)
        now.pop("videos", None)
    differ |= {k: (tuned[k], v) for k, v in now.items() if k in tuned and tuned[k] != v}
    return ", ".join(f"{k}={a} (now {b})" for k, (a, b) in differ.items()) or None


def test_from(df: pd.DataFrame, split: str, test_size: float, seed: int) -> str | None:
    """For a time split, the first publish time in its test set (ISO), else None."""
    if split != "time" or df.empty:
        return None
    _, test = split_frame(df, split, test_size=test_size, seed=seed)
    if not len(test):
        return None
    return pd.Timestamp(df["published_at"].iloc[test].min()).isoformat()


def test_tied(df: pd.DataFrame, split: str, test_size: float, seed: int) -> int | None:
    """For a time split, how many test videos were published at its first publish time."""
    if split != "time" or df.empty:
        return None
    _, test = split_frame(df, split, test_size=test_size, seed=seed)
    if not len(test):
        return None
    rows = df.iloc[test]
    first = rows["published_at"].min()
    return int(rows.loc[rows["published_at"] == first, "video_id"].nunique())


def load_config(path: str | Path) -> TrainConfig:
    return config_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def config_from_dict(data: dict) -> TrainConfig:
    known = {f.name for f in fields(TrainConfig)}
    data = {k: v for k, v in data.items() if k in known}
    if "quantiles" in data:
        data["quantiles"] = tuple(data["quantiles"])
    return TrainConfig(**data)
