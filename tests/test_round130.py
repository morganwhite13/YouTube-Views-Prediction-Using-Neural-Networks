"""Round 130: the early-views forecast. Snapshots under an hour old are not calibration pairs;
the late surprise is measured as track forecasts it (the early row at the later age); the
persistence isn't extrapolated beyond the early ages fitted; the range always contains the
median; views can't be older than the video."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from ytviews import nowcast as N
from ytviews.predictor import Predictor, VideoInput

VIDEO = VideoInput(title="I Survived 100 Days in Minecraft", subscribers=100_000, category_id="20")


def test_a_snapshot_under_an_hour_old_is_not_a_pair():
    t = pd.Timestamp("2024-01-01", tz="UTC")
    df = pd.DataFrame({
        "video_id": ["a", "a", "a", "b", "b"],
        "published_at": [t] * 5,
        "fetched_at": [t - pd.Timedelta(hours=2), t + pd.Timedelta(minutes=5),
                       t + pd.Timedelta(days=3), t + pd.Timedelta(days=1),
                       t + pd.Timedelta(days=7)],
        "views": [0, 40, 900, 100, 700],
    })  # fmt: skip
    early, late = N.snapshot_pairs(df)
    assert early["views"].tolist() == [100]  # was [0, 100]: a is left with one snapshot


def test_the_late_surprise_uses_the_early_rows_inputs():
    seen = []

    class Feats:
        def transform(self, df):
            seen.append(df.copy())
            return np.zeros((len(df), 1))

    class Reg:
        def predict(self, x):
            return np.zeros(len(x))

    t = pd.Timestamp("2024-01-01", tz="UTC")
    early = pd.DataFrame(
        {
            "video_id": ["a"],
            "published_at": [t],
            "views": [10],
            "fetched_at": [t + pd.Timedelta(days=1)],
            "channel_views": [1e6],
        }
    )
    late = early.assign(fetched_at=t + pd.Timedelta(days=9), views=50, channel_views=5e6)
    N._surprises(Feats(), Reg(), early, late)
    later = seen[1]
    assert later["channel_views"].iloc[0] == 1e6  # was 5e6: known only at the later fetch
    assert later["fetched_at"].iloc[0] == t + pd.Timedelta(days=9)


def test_the_age_term_is_not_extrapolated():
    nc = {"form": N.RAMP, "a": 0.0, "b": 0.5, "c": 0.4, "age_range": [0.6, 0.8]}
    at_fit = N.surprise_ahead(nc, 1.0, np.expm1(0.8), 2.0)
    months_in = N.surprise_ahead(nc, 1.0, 60.0, 2.0)
    assert months_in == pytest.approx(at_fit)  # was 0.5 + 0.4 * 4.1 = 2.1: a lead doubled
    old = dict(nc)
    del old["age_range"]  # a model saved before: as it was
    assert N.surprise_ahead(old, 1.0, 60.0, 2.0) == pytest.approx(0.5 + 0.4 * np.log1p(60))


def _live(days_ago=1.0):
    published = datetime.now(timezone.utc) - timedelta(days=days_ago)
    return VideoInput(**{**VIDEO.__dict__, "published_at": published})


def test_the_range_contains_the_median(trained):
    p = Predictor.load(trained[0])
    nc = p.meta["nowcast"]
    nc["resid_qz"] = [0.2, 0.9]  # skewed residuals: a positive 10% quantile
    nc["resid_q"] = [0.1, 0.3]
    f = p.track(_live(), observed_views=1000, observed_age_days=1.0).forecast
    assert (f["low"] <= f["median"]).all()  # was above it


def test_views_older_than_the_video_are_refused(trained):
    p = Predictor.load(trained[0])
    with pytest.raises(ValueError, match="older than the video"):
        p.track(_live(days_ago=0.1), observed_views=1000, observed_age_days=1.0)
    p.track(_live(days_ago=3.0), observed_views=1000, observed_age_days=1.0)  # seen at day 1: fine
