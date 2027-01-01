"""Forecast a live video's final views from its early views ("nowcasting").

After a video is published its early numbers say a lot: a video that is 2x ahead of the model's
expectation after one day usually stays ahead. How much of that lead persists is *measured*,
not assumed: for held-out videos fetched at two different ages (``ytviews refresh`` builds
these snapshot pairs) we regress the later surprise on the earlier one,

    surprise_late = a + b * surprise_early + c * surprise_early * log1p(age_early)

where ``surprise = log1p(actual views) - log1p(predicted views)``. The ``c`` term lets very early
surprises (an hour in) count for less than surprises after a week.

The pairs are at least ``MIN_RATIO`` apart in age, so the fit says nothing about forecasts a
few hours ahead; applied there it would jump away from the views just seen. Below that
horizon the forecast ramps from "the surprise stays as it is" (``h = 0``) to the fitted value
(``h = log(MIN_RATIO)``), with ``h = log(age_late / age_early)``. (A form that made the surprise
decay with ``h`` everywhere, tried instead, was no better on held-out synthetic pairs: log
error 0.146 against 0.141 for this one on 121 pairs, and level on another dataset.) The
spread of the residuals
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
from datetime import timedelta, timezone
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from .features import MIN_AGE_DAYS, age_days, log_views

if TYPE_CHECKING:  # pragma: no cover
    from .features import FeatureBuilder
    from .predictor import Predictor, VideoInput
    from .train import NeuralRegressor

MIN_PAIRS = 20
MIN_SPREAD = 0.02  # the forecast range's narrowest scale (log views), however near the horizon
MIN_RATIO = 1.5  # snapshot pairs are at least this far apart in age
RAMP = "ramp"  # meta["nowcast"]["form"]: the fit, ramped in below log(MIN_RATIO)
DECAY = "decay"  # a horizon-decay form some development builds saved
FALLBACK: dict[str, Any] = {
    "a": 0.0, "b": 1.0, "c": 0.0, "resid_q": None, "n_pairs": 0, "calibrated": False,
}  # fmt: skip


class TrackInputError(ValueError):
    """Views or a publish time that can't be forecast from: the caller's to fix (the API's
    422), unlike an error from deeper down, whose message may name server internals."""


def snapshot_pairs(
    df: pd.DataFrame, min_ratio: float = MIN_RATIO
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(earliest, latest) snapshot of each video whose later age is >= ``min_ratio`` x earlier.

    Snapshots under an hour after publishing (or before it: a premiere fetched before it
    aired, a misdated import) are left out: ``track`` refuses views that young, and ages are
    clipped to an hour, so such a snapshot would be scored as an hour's views."""
    raw = (df["fetched_at"] - df["published_at"]).dt.total_seconds() / 86400.0
    df = df[raw.to_numpy() >= MIN_AGE_DAYS]
    df = df.assign(_age=age_days(df)).sort_values(["video_id", "fetched_at"])
    first = df.groupby("video_id").head(1).set_index("video_id")
    last = df.groupby("video_id").tail(1).set_index("video_id")
    ok = last.index[last["_age"] >= min_ratio * first.loc[last.index, "_age"]]
    return (
        first.loc[ok].reset_index().drop(columns="_age"),
        last.loc[ok].reset_index().drop(columns="_age"),
    )


def _surprises(features, reg, early: pd.DataFrame, late: pd.DataFrame):
    """(early surprise, late surprise). The late one is measured against the model's view of
    the *early* snapshot at the later age, as ``track`` forecasts: the late row's own inputs
    (its channel's statistics, fetched then) are not known at the early age."""
    e1 = log_views(early["views"].to_numpy()) - reg.predict(features.transform(early))
    later = early.assign(fetched_at=late["fetched_at"].to_numpy())
    e2 = log_views(late["views"].to_numpy()) - reg.predict(features.transform(later))
    return e1, e2


def fit_nowcast(features: FeatureBuilder, reg: NeuralRegressor, df: pd.DataFrame) -> dict:
    """Calibrate the persistence of early surprises on (ideally held-out) snapshot pairs."""
    early, late = snapshot_pairs(df)
    if len(early) < MIN_PAIRS:
        return dict(FALLBACK, n_pairs=len(early))
    e1, e2 = _surprises(features, reg, early, late)
    la = np.log1p(age_days(early).to_numpy())
    horizon = np.log(age_days(late).to_numpy() / age_days(early).to_numpy())
    x = np.column_stack([np.ones_like(e1), e1, e1 * la])
    enough = len(e1) >= 2.5 * MIN_PAIRS  # enough pairs for the age interaction and the spread
    if not enough:
        x = x[:, :2]
    coef, *_ = np.linalg.lstsq(x, e2, rcond=None)
    resid = e2 - x @ coef
    coef = list(coef) + [0.0] * (3 - len(coef))
    out = {
        "form": RAMP,
        "a": float(coef[0]),
        "b": float(coef[1]),
        "c": float(coef[2]),
        "resid_q": [float(np.quantile(resid, 0.1)), float(np.quantile(resid, 0.9))],
        "n_pairs": int(len(e1)),
        "calibrated": True,
        # the early ages the fit saw, log1p(days): the age term isn't extrapolated beyond them
        "age_range": [float(la.min()), float(la.max())],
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
    e1, e2 = _surprises(features, reg, early, late)
    la = _clip_age(nowcast, np.log1p(age_days(early).to_numpy()))
    horizon = np.log(age_days(late).to_numpy() / age_days(early).to_numpy())
    # the mean, as the least-squares fit's intercept: the stored residual range is around it
    if nowcast.get("form") == DECAY:
        a = float(
            np.mean(e2 - e1 * np.maximum(1 + horizon * (nowcast["b"] + nowcast["c"] * la), 0))
        )
    else:  # pairs are all past the ramp
        a = float(np.mean(e2 - e1 * (nowcast["b"] + nowcast["c"] * la)))
    return dict(nowcast, a=a)


def _clip_age(nc: dict, la):
    """``log1p(age)`` held to the early ages the fit saw (models saved before: unclipped). When
    they all sit near one age, b and c are only known together there."""
    bounds = nc.get("age_range")
    return np.clip(la, *bounds) if bounds else la


def surprise_ahead(nc: dict, e1, age_early, horizon):
    """The surprise expected ``horizon`` = log(age ratio) after one of ``e1`` at ``age_early``."""
    la = _clip_age(nc, np.log1p(age_early))
    if nc.get("form") == DECAY:
        return nc["a"] + e1 * np.maximum(1 + horizon * (nc["b"] + nc["c"] * la), 0.0)
    fitted = nc["a"] + e1 * (nc["b"] + nc["c"] * la)
    if nc.get("form") != RAMP:  # saved before the ramp: the fit at every horizon
        return fitted + 0 * np.asarray(horizon, float)
    w = np.clip(np.asarray(horizon, float) / np.log(MIN_RATIO), 0.0, 1.0)
    return (1 - w) * e1 + w * fitted


def _ramped(width: np.ndarray, w: np.ndarray) -> np.ndarray:
    """A range side's width ramped in from MIN_SPREAD (w = 0) to its full size (w = 1)."""
    return np.where(width > MIN_SPREAD, MIN_SPREAD + w * (width - MIN_SPREAD), width)


@dataclass
class Nowcast:
    observed_views: float
    observed_age_days: float
    expected_views: float  # what the model expected by now, before seeing any views
    calibrated: bool
    forecast: pd.DataFrame  # days, low, median, high
    notes: tuple[str, ...] = ()  # caveats about the inputs, as with a prediction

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
    from .predictor import PUBLISH_NOW_SLACK  # imported here: predictor imports this module

    if not np.isfinite(observed_views) or observed_views < 0:
        raise TrackInputError(
            f"the observed views must be a count of 0 or more, not {observed_views}"
        )
    if observed_age_days < MIN_AGE_DAYS:
        # the model's expectation is never younger than an hour (ages are clipped there in
        # training): earlier views would be compared with an hour's worth, and read as behind
        raise TrackInputError("the views must be at least an hour old to compare with the model")
    if predictor.target != "views":
        raise TrackInputError(
            f"forecasting from early views needs a views model, not {predictor.target}"
        )
    nc = predictor.meta.get("nowcast") or FALLBACK
    reg, feats = predictor.regressor, predictor.features
    if video.published_at is None:  # a live video: published observed_age_days ago, not "now"
        # (otherwise it is scored as a planned upload: publish hour and weekday of the current
        # time, and counted as one more upload on the channel)
        # by the video's own clock: a snapshot's (as_of) or now
        published = video._now() - timedelta(days=float(observed_age_days))
        video = replace(video, published_at=published)
    else:
        published = video.published_at
        published = published if published.tzinfo else published.replace(tzinfo=timezone.utc)
        if published >= video._now() - PUBLISH_NOW_SLACK:
            # within the slack it would be scored as a planned upload (one more on the
            # channel, no wait): a video with views is already out
            raise TrackInputError(
                "published_at is not in the past, but the video already has views"
            )
        slack = timedelta(hours=1)  # clocks and rounding
        if published + timedelta(days=float(observed_age_days)) > video._now() + slack:
            raise TrackInputError(
                "the views are older than the video: published_at plus the age of the views "
                "is in the future"
            )
    now = replace(video, age_days=float(observed_age_days))
    m1 = float(reg.predict(feats.transform(pd.DataFrame([now.to_row()])))[0])
    e1 = float(log_views(observed_views)) - m1
    # sorted: trajectory() sorts its days, and the labels below must line up with its rows
    future = tuple(sorted(d for d in days if d > observed_age_days)) or (observed_age_days * 2,)
    ahead = np.log(np.asarray(future, float) / observed_age_days)
    shift = surprise_ahead(nc, e1, observed_age_days, ahead)
    base = predictor.trajectory(video, future)
    median = np.log1p(base["median"].to_numpy()) + shift
    if nc.get("spread") and nc.get("resid_qz"):  # range widens with how far ahead it reaches
        s0, s1 = nc["spread"]
        scale = s0 + s1 * ahead
        if nc.get("form") == RAMP:  # the fit says nothing below log(MIN_RATIO), as for the
            # median: ramp the range in from its narrowest, or a forecast hours ahead keeps
            # the width of one 50% further on
            w = np.clip(ahead / np.log(MIN_RATIO), 0.0, 1.0)
            scale = MIN_SPREAD + w * (scale - MIN_SPREAD)
        low, high = median + nc["resid_qz"][0] * scale, median + nc["resid_qz"][1] * scale
    elif nc.get("resid_q"):  # too few pairs for the scaled range (or saved before it): fixed
        lo_q, hi_q = (np.asarray(v, float) for v in nc["resid_q"])
        if nc.get("form") == RAMP:  # ramped in from its narrowest, as the scaled range is
            w = np.clip(ahead / np.log(MIN_RATIO), 0.0, 1.0)
            lo_q, hi_q = -_ramped(-lo_q, w), _ramped(hi_q, w)
        low, high = median + lo_q, median + hi_q
    else:  # uncalibrated: keep the model's own (wider) range around the shifted median,
        # ramped in as the calibrated ranges are: hours ahead, a new video's full range of
        # outcomes is not the uncertainty left
        base_mid = np.log1p(base["median"].to_numpy())
        lo_w = np.maximum(base_mid - np.log1p(base["low"].to_numpy()), 0.0)
        hi_w = np.maximum(np.log1p(base["high"].to_numpy()) - base_mid, 0.0)
        w = np.clip(ahead / np.log(MIN_RATIO), 0.0, 1.0)
        low, high = median - _ramped(lo_w, w), median + _ramped(hi_w, w)
    # a range around the median: skewed residuals can put their 10% quantile above zero
    low, high = np.minimum(low, median), np.maximum(high, median)
    floor = float(observed_views)  # cumulative views never go down
    out = pd.DataFrame(
        {
            "days": list(future),
            "low": np.maximum.accumulate(np.maximum(np.expm1(low), floor)),
            "median": np.maximum.accumulate(np.maximum(np.expm1(median), floor)),
            "high": np.maximum.accumulate(np.maximum(np.expm1(high), floor)),
        }
    )
    row = pd.DataFrame([now.to_row()])
    notes = tuple(feats.range_notes(row)[0]) + now.input_notes()
    # the forecast's furthest age too: past the training ages the model only extrapolates
    last = replace(video, age_days=float(max(future)))
    notes += tuple(n for n in feats.range_notes(pd.DataFrame([last.to_row()]))[0]
                   if n not in notes)  # fmt: skip
    return Nowcast(
        observed_views=float(observed_views),
        observed_age_days=float(observed_age_days),
        expected_views=max(float(np.expm1(m1)), 0.0),  # a count, as predict_frame clips
        calibrated=bool(nc.get("calibrated")),
        forecast=out,
        notes=notes,
    )
