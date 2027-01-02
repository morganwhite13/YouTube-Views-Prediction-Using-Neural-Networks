"""End-to-end experiment: split -> fit features -> train NN + baselines -> report -> save."""

from __future__ import annotations

import json
import math
import platform
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import __version__
from .baselines import default_baselines
from .evaluate import (
    NN_ONLY_NAME,
    OURS_NAME,
    permutation_importance,
    regression_metrics,
    split_frame,
    split_groups,
)
from .features import (
    FeatureBuilder,
    add_channel_history,
    age_days,
    drop_channel_context,
    drop_thumbnails,
    log_views,
)
from .nowcast import fit_nowcast, recentre
from .predictor import Predictor
from .train import BlendedRegressor, NeuralRegressor, TrainConfig

BLEND_WEIGHTS = np.round(np.linspace(0, 1, 11), 2)


def dataset_summary(df: pd.DataFrame, target: str = "views") -> dict[str, Any]:
    # once per video (its newest snapshot): a video fetched often would count many times
    newest = df.sort_values("fetched_at").drop_duplicates("video_id", keep="last") \
        if "fetched_at" in df else df  # fmt: skip
    return {
        "rows": int(len(df)),
        "videos": int(df["video_id"].nunique()),
        "channels": int(df["channel_id"].nunique()),
        "categories": int(df["category_id"].nunique()),
        "median_views": float(newest["views"].median()),
        **(
            {f"median_{target}": float(newest[target].median())}
            if target != "views" and target in newest
            else {}
        ),  # fmt: skip
        "published_range": [str(df["published_at"].min()), str(df["published_at"].max())],
        # .all() of nothing is True: an empty database isn't "synthetic"
        "synthetic": bool(
            len(df) and df["channel_id"].astype(str).str.startswith("UCsynthetic").all()
        ),
    }


TARGETS = ("views", "likes", "comments")


def _fit_regressor(df, features, config, log, context_dropout, target="views", split="time"):
    df = drop_channel_context(df, context_dropout, seed=config.seed)
    df = drop_thumbnails(df, seed=config.seed, enabled=features.uses_thumbnails)
    inputs = features.transform(df)
    reg = NeuralRegressor(
        config, features.n_numeric, features.embed_dims, features.n_categories, features.age_stats
    )
    augmented = df["_augmented"].eq(True).to_numpy() if "_augmented" in df else None
    reg.fit(
        inputs,
        log_views(df[target].to_numpy()),
        # members stop early and calibrate on held-out videos; a channel split holds out whole
        # channels, so they do too, or the range is set on channels the member has seen
        groups=split_groups(df, split),
        log=log,
        augmented=augmented,
    )
    return reg


def _fit_gbm(df, features, seed, context_dropout=0.3, augmented_weight=0.3, target="views"):
    """LightGBM for the blend, trained on the same augmented rows as the network.

    Without the copies that lack channel history it has barely seen a subscribers-only
    input, and the blend inherits that blind spot.
    """
    from .baselines import LightGBMBaseline

    df = drop_channel_context(df, context_dropout, seed=seed)
    df = drop_thumbnails(df, seed=seed, enabled=features.uses_thumbnails)
    augmented = df["_augmented"].eq(True).to_numpy() if "_augmented" in df else None
    weight = None if augmented is None else np.where(augmented, augmented_weight, 1.0)
    model = LightGBMBaseline(features, seed)
    model.fit(df, features.transform(df), log_views(df[target].to_numpy()), sample_weight=weight)
    return model.model_


MIN_BLEND_ROWS = 10  # inner-split videos needed to choose a blend weight and calibrate it


def _choose_blend_weight(train, split, features, config, log, context_dropout, target="views"):
    """Pick the network/LightGBM mix on an inner split of the training data.

    Returns ``(weight, interval_scale, half_width_floor)``. The network's range is calibrated
    for the network alone; the blended median is usually more accurate, so the range is
    re-calibrated on the same inner split (see :func:`_calibrate_blend`).
    """
    itr, iva = split_frame(train, split, test_size=0.2, seed=config.seed)
    # Counted in videos, not rows: ten snapshots of one video are one video's errors, and
    # the weight and the served range's stretch would be fitted to it alone. The inner
    # network also needs 2 groups (channels, with a channel split) to train and stop on.
    videos = train["video_id"].to_numpy()
    n_val, n_inner = len(pd.unique(videos[iva])), len(pd.unique(videos[itr]))
    inner_groups = len(np.unique(split_groups(train.iloc[itr], split))) if len(itr) else 0
    if n_val < MIN_BLEND_ROWS or n_inner < MIN_BLEND_ROWS or inner_groups < 2:
        # e.g. most videos share the newest publish date, so a time split leaves nothing
        # after the cutoff: no basis for a mix or its range. Use the network alone.
        log(f"Too few videos for an inner validation split ({n_val} to validate, {n_inner} "
            f"to train in {inner_groups} group(s)); using the network alone")  # fmt: skip
        return 1.0, None, None
    inner, val = train.iloc[itr].reset_index(drop=True), train.iloc[iva].reset_index(drop=True)
    # Features fitted on the inner rows only, as the final model's are fitted without the test
    # rows: otherwise the encoders, scalers and category ids have seen the validation rows,
    # and the blend weight and range are tuned on partly in-sample inputs.
    features = FeatureBuilder(
        text_encoder=features.text_encoder, text_dim=features.text_dim,
        image_encoder=features.image_encoder, target=target,
    ).fit(inner)  # fmt: skip
    small = TrainConfig(**{**config.to_dict(), "quantiles": config.quantiles, "ensemble": 2})
    nn = _fit_regressor(inner, features, small, None, context_dropout, target, split)
    gbm = _fit_gbm(inner, features, config.seed, context_dropout, config.augmented_weight, target)
    x_val, y_val = features.transform(val), log_views(val[target].to_numpy())
    p_nn = nn.predict(x_val)
    # LightGBM as the blend will use it: extended along the network's growth curve below the
    # youngest training age (see BlendedRegressor.age_floor).
    extend = BlendedRegressor(nn, gbm, features, 0.0, age_floor=features.age_floor)
    p_gbm = extend.gbm_median(x_val, p_nn)
    q = nn.predict_quantiles(x_val)
    # A non-finite row would make every weight's error NaN (and min() pick the first, 0.0)
    # and the range's floor and scale NaN, so every served range: left out
    ok = np.isfinite(p_nn) & np.isfinite(p_gbm) & np.isfinite(y_val) & np.isfinite(q).all(1)
    if not ok.all():
        log(f"Left {int((~ok).sum())} inner-validation rows with non-finite values out of "
            "the blend and its range")  # fmt: skip
        p_nn, p_gbm, y_val, q = p_nn[ok], p_gbm[ok], y_val[ok], q[ok]
    if len(y_val) < MIN_BLEND_ROWS:
        log(f"Too few finite inner-validation rows ({len(y_val)}); using the network alone")
        return 1.0, None, None
    errors = {w: float(np.abs(w * p_nn + (1 - w) * p_gbm - y_val).mean()) for w in BLEND_WEIGHTS}
    best = min(errors, key=errors.get)
    log(
        f"Blend weight for the network: {best:.1f} (inner-val MAE {errors[best]:.3f}; "
        f"network alone {errors[1.0]:.3f}, LightGBM alone {errors[0.0]:.3f})"
    )
    blended = best * p_nn + (1 - best) * p_gbm
    scale = _calibrate_blend(q, blended, y_val, nn.quantiles)
    return float(best), scale, _half_width_floor(q, nn.quantiles)


def _half_width_floor(q, quantiles) -> tuple[float, float]:
    """A tenth of the typical lower and upper half-width (log units): the least a row's range
    is stretched from, in calibration and in prediction alike (see :func:`_calibrate_blend`)."""
    mid = quantiles.index(0.5)
    lo, hi = q[:, mid] - q[:, 0], q[:, -1] - q[:, mid]
    return max(0.1 * float(np.median(lo)), 1e-6), max(0.1 * float(np.median(hi)), 1e-6)


def _calibrate_blend(q, blended, y, quantiles) -> tuple[float, float]:
    """Stretch factors for the lower and upper half of the blended range (split conformal).

    The blended range is ``blended - s_lo * (p50 - p10)`` to ``blended + s_hi * (p90 - p50)``,
    using the network's own half-widths. Each side is calibrated separately to miss its own
    share (10% below, 10% above), so a lopsided error distribution gets a lopsided range. A
    factor rather than a fixed shift carries over from the small inner-split network to the
    final, larger one, whose range has a different width.

    How well it carries over depends on how hard the inner validation videos are next to the
    test ones. On the README data they are harder (MAE 0.59 vs 0.50) and the range covers
    87%; on the same generator dated two days later they are easier (0.51 vs 0.53) and it
    covers 75-78%. Never stretching a side below the network's own calibrated half-width
    (factors at least 1) was measured on both, two seeds each: coverage 87/88% -> 89/89% and
    78/75% -> 85/85%, but ranges 6-22% wider and the 80% interval score worse on all four
    (2.284/2.291/2.195/2.194 -> 2.309/2.317/2.222/2.224). Kept as it is.
    """
    mid = quantiles.index(0.5)
    lo, hi = q[:, mid] - q[:, 0], q[:, -1] - q[:, mid]
    # Floor each half-width at a tenth of its typical size: where the network's calibration
    # collapsed a side to (almost) nothing, dividing by it would give factors in the millions
    # and stretch every other row's range with them. (On the bundled data it never binds.)
    # Prediction applies the same floor, or such a row would get a zero-width side.
    f_lo, f_hi = _half_width_floor(q, quantiles)
    r_lo = (blended - y) / np.maximum(lo, f_lo)
    r_hi = (y - blended) / np.maximum(hi, f_hi)
    n = len(y)

    def level(miss: float) -> float:
        return min(1.0, math.ceil((n + 1) * (1 - miss)) / n)

    s_lo = float(np.quantile(r_lo, level(quantiles[0])))
    s_hi = float(np.quantile(r_hi, level(1 - quantiles[-1])))
    return max(s_lo, 0.05), max(s_hi, 0.05)


def _lightgbm_available() -> bool:
    try:
        import lightgbm  # noqa: F401
    except ImportError:
        return False
    return True


def run_experiment(
    df: pd.DataFrame,
    out_dir: str | Path,
    *,
    split: str = "time",
    test_size: float = 0.2,
    text_encoder: str = "auto",
    image_encoder: str = "auto",
    config: TrainConfig | None = None,
    baselines: bool = True,
    refit: bool = True,
    blend: bool = True,
    context_dropout: float = 0.3,
    target: str = "views",
    log: Callable[[str], None] = print,
    tuned_with: dict | None = None,
) -> dict[str, Any]:
    """Train and evaluate; save the final model and a report into ``out_dir``.

    ``tuned_with``: how the config was tuned (see ``tune.save_config``), kept in meta.json so
    a later retrain (``ytviews update``) can check it against the data it retrains on.

    ``target`` is what to predict: ``views`` (default), ``likes`` or ``comments``. Views always
    stay an input-side signal through the channel's history; likes and comments are never
    inputs.
    """
    if target not in TARGETS:
        raise ValueError(f"unknown target {target!r}; choose from {TARGETS}")
    config = config or TrainConfig()
    out_dir = Path(out_dir)
    t0 = time.time()
    df = add_channel_history(df).reset_index(drop=True)
    if target != "views":
        before = len(df)
        df = df[df[target].notna()].reset_index(drop=True)  # hidden like/comment counts
        log(f"Target '{target}': {len(df)} of {before} rows have it")
    tr_idx, te_idx = split_frame(df, split, test_size, seed=config.seed)
    if len(te_idx) == 0 or len(tr_idx) == 0:
        raise ValueError(
            f"The '{split}' split left no {'test' if len(te_idx) == 0 else 'training'} rows "
            f"({df['channel_id'].nunique()} channel(s), {df['video_id'].nunique()} videos); "
            "collect more data or choose another --split"
        )
    train, test = df.iloc[tr_idx].reset_index(drop=True), df.iloc[te_idx].reset_index(drop=True)
    log(f"Split '{split}': {len(train)} train rows / {len(test)} test rows")

    features = FeatureBuilder(
        text_encoder=text_encoder, image_encoder=image_encoder, target=target
    ).fit(train)
    log(
        f"Text encoder: {features.encoder_kind} ({features.embed_dims['title']} dims); "
        f"thumbnails: {features.image_kind}"
    )
    y_train, y_test = log_views(train[target].to_numpy()), log_views(test[target].to_numpy())

    log("Training neural network ensemble...")
    nn = _fit_regressor(train, features, config, log, context_dropout, target, split)
    x_train, x_test = features.transform(train), features.transform(test)
    mid = nn.quantiles.index(0.5)
    reg: NeuralRegressor | BlendedRegressor = nn
    weight = 1.0
    if blend and _lightgbm_available():
        log("Choosing the network/LightGBM blend on an inner split...")
        weight, scale, floor = _choose_blend_weight(
            train, split, features, config, log, context_dropout, target
        )
        gbm = _fit_gbm(
            train, features, config.seed, context_dropout, config.augmented_weight, target
        )
        reg = BlendedRegressor(
            nn,
            gbm,
            features,
            weight,
            interval_scale=scale,
            age_floor=features.age_floor,
            half_width_floor=floor,
        )
    q = reg.predict_quantiles(x_test)
    results = {OURS_NAME: regression_metrics(y_test, q[:, mid], (q[:, 0], q[:, -1]))}
    # what `ytviews monitor` compares with: each test video once, at its newest snapshot, as
    # it scores new videos (all snapshots weight videos and ages differently)
    newest = (test.reset_index(drop=True).assign(_i=np.arange(len(test)))
              .sort_values("fetched_at").drop_duplicates("video_id", keep="last")["_i"]
              .to_numpy())  # fmt: skip
    latest_reference = regression_metrics(
        y_test[newest], q[newest, mid], (q[newest, 0], q[newest, -1])
    ) | {"n_videos": len(newest)}  # how much the monitor can trust it
    if isinstance(reg, BlendedRegressor):
        q_nn = nn.predict_quantiles(x_test)
        results[NN_ONLY_NAME] = regression_metrics(y_test, q_nn[:, mid], (q_nn[:, 0], q_nn[:, -1]))
    test_pred = pd.DataFrame(
        {
            "video_id": test["video_id"],
            "fetched_at": test["fetched_at"],
            "title": test["title"],
            "views": test[target],  # the actual value of the target
            "pred_low": np.expm1(q[:, 0]),
            "pred_median": np.expm1(q[:, mid]),
            "pred_high": np.expm1(q[:, -1]),
        }
    )

    segments = coverage_by_segment(test, test_pred)

    if baselines:
        for model in default_baselines(features):
            log(f"Fitting baseline: {model.name}")
            model.fit(train, x_train, y_train)
            results[model.name] = regression_metrics(y_test, model.predict(test, x_test))

    log("Computing permutation importance...")
    importance = permutation_importance(reg.predict, x_test, y_test)
    nowcast = None
    if target == "views":
        nowcast = fit_nowcast(features, reg, test)  # held-out videos only
        log(
            f"Early-views forecast: calibrated on {nowcast['n_pairs']} held-out snapshot pairs"
            if nowcast["calibrated"]
            else "Early-views forecast: not enough snapshot pairs (run `ytviews refresh` later)"
        )

    final_reg, final_features, trained_on = reg, features, "train split"
    if refit:
        log("Refitting on all data for the saved model...")
        final_features = FeatureBuilder(
            text_encoder=text_encoder, image_encoder=image_encoder, target=target
        )
        final_features.fit(df)
        final_reg = _fit_regressor(df, final_features, config, log, context_dropout, target,
                                   split)  # fmt: skip
        if isinstance(reg, BlendedRegressor):
            gbm = _fit_gbm(
                df, final_features, config.seed, context_dropout, config.augmented_weight, target
            )
            final_reg = BlendedRegressor(
                final_reg, gbm, final_features, weight, interval_scale=scale,
                age_floor=final_features.age_floor, half_width_floor=floor,
            )  # fmt: skip
        trained_on = "all data"
        if nowcast is not None:
            # In-sample for the refit model, but measured on fresh synthetic videos it is far
            # closer to the saved model's real intercept than the held-out model's (|error|
            # 0.048 vs 0.224 and 0.012 vs 0.064, two seeds): the model's own bias moves more.
            nowcast = recentre(nowcast, final_features, final_reg, test)

    meta = {
        "version": __version__,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "target": target,
        "split": split,
        "test_size": test_size,
        # what the saved model uses (a refit on all data may find thumbnails the train split
        # had too few of), and what was asked for: `update` retrains with the request, so one
        # run before thumbnails were cached doesn't switch them off for good
        "text_encoder": final_features.encoder_kind,
        "image_encoder": final_features.image_kind,
        "requested": {"text_encoder": text_encoder, "image_encoder": image_encoder},
        # what the scored (train-split) model used: every metric here is that model's
        "evaluated_with": {
            "text_encoder": features.encoder_kind,
            "image_encoder": features.image_kind,
        },
        # what was held out, as counted (test_size is a share of rows, or of channels)
        "held_out": {
            "videos": int(test["video_id"].nunique()),
            "rows": int(len(test)),
            "of_videos": int(df["video_id"].nunique()),
        },  # fmt: skip
        "trained_on": trained_on,
        "context_dropout": context_dropout,
        "blend_weight": weight,
        "train_config": config.to_dict(),
        **({"tuned_with": tuned_with} if tuned_with else {}),
        # what the saved model was trained on: without a refit that is the train split only
        "dataset": dataset_summary(df if refit else train, target),
        "metrics": results,
        "monitor_reference": latest_reference,
        "importance": importance,
        "coverage_by_segment": segments,
        "nowcast": nowcast,
        "elapsed_s": round(time.time() - t0, 1),
    }
    # an earlier run's reports in the same folder would otherwise outlive it next to the new
    # meta.json (a run stopped after the save, or no matplotlib for a new report.png)
    for stale in ("test_predictions.csv", "report.md", "MODEL_CARD.md", "report.png"):
        (Path(out_dir) / stale).unlink(missing_ok=True)
    Predictor(final_features, final_reg, meta).save(out_dir)
    log_experiment(out_dir, meta)
    test_pred.to_csv(out_dir / "test_predictions.csv", index=False)
    (out_dir / "report.md").write_text(render_report(meta), encoding="utf-8")
    (out_dir / "MODEL_CARD.md").write_text(render_model_card(meta), encoding="utf-8")
    from .report_html import _band

    _maybe_plot(out_dir, test_pred, importance, target,
                band=_band(meta)[1].replace("–", "-"))  # fmt: skip
    return meta


EXPERIMENTS_FILE = "experiments.jsonl"


def log_experiment(out_dir: Path, meta: dict[str, Any]) -> Path:
    """Append one line per training run next to the model folder.

    Model folders get overwritten (``models/latest``); this log keeps every run's settings and
    scores so they can be compared later with ``ytviews experiments``.
    """
    ours = meta["metrics"].get(OURS_NAME, {})
    gbm = meta["metrics"].get("lightgbm (all features)", {})
    record = {
        "created_at": meta["created_at"],
        "model_dir": str(out_dir),
        "target": meta.get("target", "views"),
        "split": meta["split"],
        "text_encoder": meta["text_encoder"],
        "image_encoder": meta.get("image_encoder"),
        "videos": meta["dataset"]["videos"],
        "synthetic": meta["dataset"].get("synthetic", False),
        "blend_weight": meta.get("blend_weight"),
        "mae_log": ours.get("mae_log"),
        "within_2x": ours.get("within_2x"),
        "coverage": ours.get("interval_coverage"),
        "lightgbm_mae_log": gbm.get("mae_log"),
        "train_config": meta["train_config"],
    }
    path = Path(out_dir).parent / EXPERIMENTS_FILE
    with path.open("a") as f:
        f.write(json.dumps(record, default=str) + "\n")
    return path


def render_model_card(meta: dict[str, Any]) -> str:
    """A short model card: what the model is for, what it was trained on, how well it does."""
    ds = meta["dataset"]
    target = meta.get("target", "views")
    ours = meta["metrics"].get(OURS_NAME, {})
    best_baseline = min(
        ((k, m) for k, m in meta["metrics"].items() if k not in (OURS_NAME, NN_ONLY_NAME)),
        key=lambda kv: kv[1]["mae_log"],
        default=(None, {}),
    )
    data_kind = "synthetic (generated by `ytviews synth`)" if ds.get("synthetic") else "YouTube"
    split_text = {
        "time": "trained on older uploads, tested on the newest",
        "channel": "tested on channels never seen in training",
        "random": "tested on randomly held-out videos (optimistic: channels appear on both sides)",
    }.get(meta["split"], meta["split"])
    cov = ours.get("interval_coverage")
    quantiles = sorted(meta["train_config"].get("quantiles", [0.1, 0.5, 0.9]))
    q_labels = " / ".join(f"p{round(q * 100)}" for q in quantiles)
    band = f"p{round(quantiles[0] * 100)}-p{round(quantiles[-1] * 100)}"
    weight = meta.get("blend_weight", 1.0)
    blend = (
        f", blended with LightGBM ({weight:.0%} network, {1 - weight:.0%} LightGBM)"
        if weight < 1
        else ""
    )
    architecture = (
        "LightGBM (the blend gave the network 0% weight: it doesn't affect predictions)"
        if weight <= 0
        else f"wide-and-deep network ensemble ({meta['train_config']['ensemble']} members){blend}"
    )
    lines = [
        f"# Model card: ytviews {target} model",
        "",
        f"* Version: ytviews {meta['version']}, trained {meta['created_at'][:10]}",
        f"* Predicts: `log1p({target})` of a video at a given age, as {q_labels}",
        f"* Architecture: {architecture}",
        f"* Inputs: title and description text (`{meta['text_encoder']}`), thumbnail "
        f"(`{meta.get('image_encoder')}`), category, length, publish time, language, channel "
        "size and the channel's earlier uploads"
        + (f" ({encoder_note(meta)})" if encoder_note(meta) else ""),
        "",
        "## Intended use",
        "",
        f"Estimating how many {target} a planned or newly published video is likely to get, and "
        "comparing alternatives (titles, thumbnails, publish times) for the same video. "
        "Predictions are ranges: the median is a typical outcome, not a promise.",
        "",
        "Not intended for judging creators, ranking people, or any decision about a person. "
        "The model cannot tell whether a title is honest about its video; optimising titles "
        "purely for its score can reward clickbait.",
        "",
        "## Training data",
        "",
        f"* Source: {data_kind}",
        f"* {ds['videos']:,} videos from {ds['channels']:,} channels ({ds['rows']:,} snapshots), "
        f"published {str(ds['published_range'][0])[:10]} to {str(ds['published_range'][1])[:10]}",
        # an older model has no per-target median: its views median, labelled as views
        f"* Median {target if f'median_{target}' in ds else 'views'} per video (newest "
        f"snapshot): {ds.get(f'median_{target}', ds['median_views']):,.0f}",
        "",
        "## Evaluation",
        "",
        f"* Split: {split_text} ({held_out_text(meta)})",
        f"* Median factor error: {_num(ours.get('median_factor_error'), '.2f')}x; "
        f"within 2x: {_num(ours.get('within_2x'), '.0%')}"
        + (f"; {band} coverage: {_num(cov, '.0%')}" if cov is not None else ""),
        f"* MAE (log): {_num(ours.get('mae_log'), '.3f')}"
        + (
            f" vs {best_baseline[1]['mae_log']:.3f} for the best baseline ({best_baseline[0]})"
            if best_baseline[0]
            else ""
        ),
        "",
        "## Limitations",
        "",
        "* Sampling: data collected through the API over-represents active, discoverable "
        "channels; expect larger errors for very small or new channels.",
        "* Snapshot timing: subscriber counts and channel history are measured when the data "
        "was fetched, not when each older video was published.",
        "* Drift: what works on YouTube changes. Check `ytviews monitor` on videos published "
        "after training and retrain when it reports degradation.",
    ]
    if ds.get("synthetic"):
        lines += [
            "* **This model was trained on synthetic data.** Its scores show the pipeline "
            "working, not accuracy on real YouTube videos.",
        ]
    return "\n".join(lines) + "\n"


def coverage_by_segment(test: pd.DataFrame, test_pred: pd.DataFrame) -> dict:
    """p10-p90 coverage on the test set by channel size (thirds) and video age."""
    inside = ((test_pred["views"] >= test_pred["pred_low"])
              & (test_pred["views"] <= test_pred["pred_high"])).to_numpy()  # fmt: skip
    out: dict[str, dict[str, dict[str, float]]] = {}
    subs = test["subscribers"].to_numpy(float)
    if np.isfinite(subs).sum() >= 30:
        cuts = np.nanquantile(subs, [1 / 3, 2 / 3])
        labels = np.where(subs <= cuts[0], "smallest third",
                          np.where(subs <= cuts[1], "middle third", "largest third"))  # fmt: skip
        labels = np.where(np.isfinite(subs), labels, "unknown")
        out["channel size"] = _shares(labels, inside, ["smallest third", "middle third",
                                                        "largest third", "unknown"])  # fmt: skip
    age = age_days(test).to_numpy()
    labels = np.select([age < 7, age < 60], ["under a week", "1 week to 2 months"], "over 2 months")
    out["video age"] = _shares(labels, inside, ["under a week", "1 week to 2 months",
                                                "over 2 months"])  # fmt: skip
    return out


def _shares(labels: np.ndarray, inside: np.ndarray, order: list[str]) -> dict:
    return {
        name: {"n": int((labels == name).sum()), "coverage": float(inside[labels == name].mean())}
        for name in order
        if (labels == name).any()
    }


def _num(x: Any, fmt: str) -> str:
    """``x`` formatted, or "–" when undefined (NaN, None): a constant target has no R², and a
    model with a prediction that isn't a number has no error."""
    return format(x, fmt) if x is not None and np.isfinite(x) else "–"


def held_out_text(meta: dict[str, Any]) -> str:
    """What was held out, as counted; older models only have the requested share (of rows for
    a time or random split, of channels for a channel split)."""
    h = meta.get("held_out")
    if h:
        return f"{h['videos']:,} of {h['of_videos']:,} videos held out"
    unit = "channels" if meta.get("split") == "channel" else "snapshots"
    return f"{meta['test_size']:.0%} of {unit} held out"


def encoder_note(meta: dict[str, Any]) -> str:
    """When the scored model used other encoders than the saved one (a refit on all data can
    find thumbnails the train split had too few of), say so: the metrics are the scored one's."""
    ev = meta.get("evaluated_with") or {}
    parts = [f"{k.split('_')[0]} {ev[k]}" for k in ("text_encoder", "image_encoder")
             if k in ev and str(ev[k]) != str(meta.get(k))]  # fmt: skip
    return f"the scores were measured with {' and '.join(parts)}" if parts else ""


def render_report(meta: dict[str, Any]) -> str:
    from .report_html import _band

    ds = meta["dataset"]
    target = meta.get("target", "views")
    _, band, cover = _band(meta)
    band = band.replace("–", "-")
    lines = [
        "# ytviews training report",
        "",
        f"* Created: {meta['created_at']}",
        f"* Data: {ds['videos']} videos from {ds['channels']} channels ({ds['rows']} rows)",
        f"* Target: `{meta.get('target', 'views')}`",
        f"* Split: `{meta['split']}` ({held_out_text(meta)})",
        f"* Text encoder: `{meta['text_encoder']}`; thumbnails: `{meta.get('image_encoder')}`"
        + (f" ({encoder_note(meta)})" if encoder_note(meta) else ""),
        f"* Saved model trained on: {meta['trained_on']}",
        "",
        "## Test-set metrics",
        "",
        "Errors are on the log scale, over every test snapshot (a video fetched several times "
        "counts once per fetch). *Median factor error* 1.8 means the typical prediction is "
        f"within 1.8x of the true {target} count.",
        "",
        "| model | MAE (log) | R² (log) | Spearman | median factor error | within 2x "
        f"| within 10x | {band} coverage |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, m in sorted(meta["metrics"].items(), key=lambda kv: kv[1]["mae_log"]):
        cov = _num(m["interval_coverage"], ".0%") if "interval_coverage" in m else "-"
        lines.append(
            f"| {name} | {_num(m['mae_log'], '.3f')} | {_num(m['r2_log'], '.3f')} | "
            f"{_num(m['spearman'], '.3f')} | "
            f"{_num(m['median_factor_error'], '.2f')}x | {_num(m['within_2x'], '.0%')} | "
            f"{_num(m['within_10x'], '.0%')} | {cov} |"
        )
    lines += [
        "",
        "## What the model relies on",
        "",
        "Permutation importance: increase in test MAE (log) when a feature group is shuffled.",
        "",
        "| feature group | MAE increase |",
        "|---|---|",
    ]
    lines += [f"| {k} | {v:+.3f} |" for k, v in meta["importance"].items()]
    segments = meta.get("coverage_by_segment") or {}
    if segments:
        lines += [
            "",
            "## Is the range right for every kind of video?",
            "",
            f"Share of test snapshots whose true count fell inside the {band} range (target "
            f"{cover:.0%}), by group. With few in a group the share is noisy: about ±"
            "100/√n points.",
            "",
            "| group | snapshots | inside the range |",
            "|---|---|---|",
        ]
        for dimension, groups in segments.items():
            for name, g in groups.items():
                lines.append(f"| {dimension}: {name} | {g['n']} | {g['coverage']:.0%} |")
    return "\n".join(lines) + "\n"


def _maybe_plot(
    out_dir: Path,
    test_pred: pd.DataFrame,
    importance: dict[str, float],
    target: str = "views",
    band: str = "p10-p90",
) -> None:
    try:
        # A standalone Figure renders without pyplot, so the caller's backend (e.g. inline
        # plots in a notebook) is left alone.
        from matplotlib.figure import Figure
    except ImportError:
        return
    fig = Figure(figsize=(13, 5.5))
    axes = fig.subplots(1, 2)
    ax = axes[0]
    yerr = np.vstack(
        [
            test_pred["pred_median"] - test_pred["pred_low"],
            test_pred["pred_high"] - test_pred["pred_median"],
        ]
    ).clip(min=0)
    ax.errorbar(
        test_pred["views"],
        test_pred["pred_median"],
        yerr=yerr,
        fmt="o",
        ms=3,
        alpha=0.35,
        elinewidth=0.6,
        color="#2f6db5",
    )
    lo = max(1, min(test_pred["views"].min(), test_pred["pred_median"].min()))
    hi = max(test_pred["views"].max(), test_pred["pred_median"].max())
    ax.plot([lo, hi], [lo, hi], "--", color="#888", lw=1)
    ax.set(
        xscale="log",
        yscale="log",
        xlabel=f"actual {target}",
        ylabel=f"predicted {target} ({band})",
        title="Test set: predicted vs actual",
    )
    ax = axes[1]
    names = list(importance)[::-1]
    ax.barh(names, [importance[n] for n in names], color="#2f6db5")
    ax.set(xlabel=f"MAE increase when shuffled (log {target})", title="Feature-group importance")
    fig.tight_layout()
    fig.savefig(out_dir / "report.png", dpi=120)


def load_report(model_dir: str | Path) -> dict[str, Any]:
    return json.loads((Path(model_dir) / "meta.json").read_text(encoding="utf-8"))
