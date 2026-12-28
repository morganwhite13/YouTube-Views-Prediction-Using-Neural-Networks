"""Forecast a live video's final views from its early views ("nowcasting").

After a video is published its early numbers say a lot: a video that is 2x ahead of the model's
expectation after one day usually stays ahead. How much of that lead persists is *measured*,
not assumed: for held-out videos fetched at two different ages (``ytviews refresh`` builds
these snapshot pairs) we regress the later surprise on the earlier one,

    surprise_late = a + surprise_early * (1 + h * (b + c * log1p(age_early)))

where ``surprise = log1p(actual views) - log1p(predicted views)`` and ``h = log(age_late /
age_early)`` is how far ahead the forecast reaches. A surprise persists unchanged at the
horizon's start (the forecast for an hour from now stays next to what was just observed) and
fades or grows with ``h``; the ``c`` term lets very early surprises (an hour in) fade faster
than surprises after a week. (The earlier form, ``a + b * e1 + c * e1 * log1p(age_early)``, applied
one damping at every horizon, so a forecast for a day ahead could jump away from the observed
views; on held-out synthetic pairs the decay form's error is also lower, 0.1327 vs 0.1337.
Models saved with that form keep it: they have no ``form`` key.) The spread of the residuals
gives the forecast range, and it grows with how far ahead the forecast reaches: the residuals'
size is fitted as ``s0 + s1 * log(age_late / age_early)`` and the range's quantiles are taken on
residuals divided by it. (One fixed width was too wide a day ahead and too narrow months ahead:
on held-out synthetic pairs it covered 91% of short-horizon outcomes but 57% of the longest,
against 82% and 72% when scaled, with the same 78% overall.)

Without enough snapshot pairs the fallback assumes the surprise persists unchanged (``b = 1``)
and keeps the model's own range; ``calibrated`` is then False and callers should say so.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from .features import age_days, log_views

if TYPE_CHECKING:  # pragma: no cover
    from .features import FeatureBuilder
    from .predictor import Predictor, VideoInput
    from .train import NeuralRegressor

MIN_PAIRS = 20
MIN_SPREAD = 0.02  # the forecast range's narrowest scale (log views), however near the horizon
DECAY = "decay"  # meta["nowcast"]["form"] of the horizon-decay fit
FALLBACK: dict[str, Any] = {
    "a": 0.0, "b": 1.0, "c": 0.0, "resid_q": None, "n_pairs": 0, "calibrated": False,
}  # fmt: skip


def snapshot_pairs(df: pd.DataFrame, min_ratio: float = 1.5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(earliest, latest) snapshot of each video whose later age is >= ``min_ratio`` x earlier."""
    df = df.assign(_age=age_days(df)).sort_values(["video_id", "fetched_at"])
    first = df.groupby("video_id").head(1).set_index("video_id")
    last = df.groupby("video_id").tail(1).set_index("video_id")
    ok = last.index[last["_age"] >= min_ratio * first.loc[last.index, "_age"]]
    return (
        first.loc[ok].reset_index().drop(columns="_age"),
        last.loc[ok].reset_index().drop(columns="_age"),
    )


def fit_nowcast(features: FeatureBuilder, reg: NeuralRegressor, df: pd.DataFrame) -> dict:
    """Calibrate the persistence of early surprises on (ideally held-out) snapshot pairs."""
    early, late = snapshot_pairs(df)
    if len(early) < MIN_PAIRS:
        return dict(FALLBACK, n_pairs=len(early))
    e1 = log_views(early["views"].to_numpy()) - reg.predict(features.transform(early))
    e2 = log_views(late["views"].to_numpy()) - reg.predict(features.transform(late))
    la = np.log1p(age_days(early).to_numpy())
    horizon = np.log(age_days(late).to_numpy() / age_days(early).to_numpy())
    x = np.column_stack([np.ones_like(e1), e1 * horizon, e1 * horizon * la])
    enough = len(e1) >= 2.5 * MIN_PAIRS  # enough pairs for the age interaction and the spread
    if not enough:
        x = x[:, :2]
    coef, *_ = np.linalg.lstsq(x, e2 - e1, rcond=None)  # the surprise's change, from e1
    resid = e2 - e1 - x @ coef
    coef = list(coef) + [0.0] * (3 - len(coef))
    out = {
        "form": DECAY,
        "a": float(coef[0]),
        "b": float(coef[1]),
        "c": float(coef[2]),
        "resid_q": [float(np.quantile(resid, 0.1)), float(np.quantile(resid, 0.9))],
        "n_pairs": int(len(e1)),
        "calibrated": True,
    }
    if enough:
        s, *_ = np.linalg.lstsq(np.column_stack([np.ones_like(horizon), horizon]),
                                np.abs(resid), rcond=None)  # fmt: skip
        spread = [max(float(s[0]), MIN_SPREAD), max(float(s[1]), 0.0)]
        z = resid / (spread[0] + spread[1] * horizon)
        out["spread"] = spread
        out["resid_qz"] = [float(np.quantile(z, 0.1)), float(np.quantile(z, 0.9))]
    return out


def recentre(nowcast: dict, features: FeatureBuilder, reg: NeuralRegressor, df: pd.DataFrame):
    """Re-estimate only the intercept for a different (refit) model.

    How strongly an early surprise persists (``b``, ``c``) and the spread of the residuals are
    properties of how videos grow, measured on held-out pairs; the intercept also absorbs the
    model's own early-vs-late bias, so it is recomputed for the model that is actually saved.
    """
    if not nowcast.get("calibrated"):
        return nowcast
    early, late = snapshot_pairs(df)
    if len(early) < MIN_PAIRS:
        return nowcast
    e1 = log_views(early["views"].to_numpy()) - reg.predict(features.transform(early))
    e2 = log_views(late["views"].to_numpy()) - reg.predict(features.transform(late))
    la = np.log1p(age_days(early).to_numpy())
    horizon = np.log(age_days(late).to_numpy() / age_days(early).to_numpy())
    # the mean, as the least-squares fit's intercept: the stored residual range is around it
    a = float(np.mean(e2 - _persisted(nowcast, e1, la, horizon)))
    return dict(nowcast, a=a)


def _persisted(nc: dict, e1, la, horizon):
    """The part of an early surprise ``e1`` that is still there ``horizon`` = log(age ratio)
    later (without the intercept); the old form ignores the horizon."""
    if nc.get("form") == DECAY:
        return e1 * np.maximum(1 + horizon * (nc["b"] + nc["c"] * la), 0.0)
    return e1 * (nc["b"] + nc["c"] * la)


@dataclass
class Nowcast:
    observed_views: float
    observed_age_days: float
    expected_views: float  # what the model expected by now, before seeing any views
    calibrated: bool
    forecast: pd.DataFrame  # days, low, median, high

    @property
    def vs_expected(self) -> float:
        return (self.observed_views + 1) / (self.expected_views + 1)


def track(
    predictor: Predictor,
    video: VideoInput,
    observed_views: float,
    observed_age_days: float,
    days: tuple[float, ...] = (1, 3, 7, 14, 30, 90, 180, 365),
) -> Nowcast:
    if observed_age_days <= 0:
        raise ValueError("observed_age_days must be positive")
    if predictor.target != "views":
        raise ValueError(
            f"forecasting from early views needs a views model, not {predictor.target}"
        )
    nc = predictor.meta.get("nowcast") or FALLBACK
    reg, feats = predictor.regressor, predictor.features
    if video.published_at is None:  # a live video: published observed_age_days ago, not "now"
        # (otherwise it is scored as a planned upload: publish hour and weekday of the current
        # time, and counted as one more upload on the channel)
        published = datetime.now(timezone.utc) - timedelta(days=float(observed_age_days))
        video = replace(video, published_at=published)
    now = replace(video, age_days=float(observed_age_days))
    m1 = float(reg.predict(feats.transform(pd.DataFrame([now.to_row()])))[0])
    e1 = float(log_views(observed_views)) - m1
    # sorted: trajectory() sorts its days, and the labels below must line up with its rows
    future = tuple(sorted(d for d in days if d > observed_age_days)) or (observed_age_days * 2,)
    ahead = np.log(np.asarray(future, float) / observed_age_days)
    shift = nc["a"] + _persisted(nc, e1, np.log1p(observed_age_days), ahead)
    base = predictor.trajectory(video, future)
    median = np.log1p(base["median"].to_numpy()) + shift
    if nc.get("spread") and nc.get("resid_qz"):  # range widens with how far ahead it reaches
        s0, s1 = nc["spread"]
        scale = s0 + s1 * np.log(np.asarray(future, float) / observed_age_days)
        low, high = median + nc["resid_qz"][0] * scale, median + nc["resid_qz"][1] * scale
    elif nc.get("resid_q"):  # models saved before the scaled range: one fixed width
        low, high = median + nc["resid_q"][0], median + nc["resid_q"][1]
    else:  # uncalibrated: keep the model's own (wider) range around the shifted median
        low = np.log1p(base["low"].to_numpy()) + shift
        high = np.log1p(base["high"].to_numpy()) + shift
    floor = float(observed_views)  # cumulative views never go down
    out = pd.DataFrame(
        {
            "days": list(future),
            "low": np.maximum.accumulate(np.maximum(np.expm1(low), floor)),
            "median": np.maximum.accumulate(np.maximum(np.expm1(median), floor)),
            "high": np.maximum.accumulate(np.maximum(np.expm1(high), floor)),
        }
    )
    return Nowcast(
        observed_views=float(observed_views),
        observed_age_days=float(observed_age_days),
        expected_views=float(np.expm1(m1)),
        calibrated=bool(nc.get("calibrated")),
        forecast=out,
    )
