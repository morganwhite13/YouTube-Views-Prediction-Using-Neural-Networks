"""Round 150: the early-views forecast (``Predictor.track``)."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from ytviews.channel_report import live_uploads
from ytviews.nowcast import FALLBACK, TrackInputError
from ytviews.predictor import Predictor, VideoInput

VIDEO = VideoInput(title="I Survived 100 Days in Minecraft", subscribers=100_000, category_id="20")


@pytest.mark.parametrize("views", [float("nan"), float("inf"), -5.0])
def test_views_that_are_not_a_count_are_refused(trained, views):
    p = Predictor.load(trained[0])
    with pytest.raises(TrackInputError, match="count"):
        p.track(VIDEO, observed_views=views, observed_age_days=1.0)


def test_a_video_published_moments_ago_with_an_hours_views_is_refused(trained):
    p = Predictor.load(trained[0])
    # within the slack it would be scored as a planned upload: one more on the channel
    video = VideoInput(
        **{**VIDEO.__dict__, "published_at": datetime.now(timezone.utc) - timedelta(minutes=2)}
    )
    with pytest.raises(TrackInputError, match="not in the past"):
        p.track(video, observed_views=100, observed_age_days=1 / 24)


def test_an_uncalibrated_forecast_hours_ahead_stays_near_the_observed_views(trained):
    p = Predictor.load(trained[0])
    p.meta["nowcast"] = dict(FALLBACK)
    f = p.track(VIDEO, observed_views=10_000, observed_age_days=23 / 24, days=(1.0, 30.0)).forecast
    near, far = f.iloc[0], f.iloc[1]
    # an hour ahead: not the model's whole range of outcomes for a new video
    assert near["high"] / near["median"] < 1.2
    assert far["high"] / far["median"] > near["high"] / near["median"]


def test_a_forecast_past_the_training_ages_says_so(trained):
    p = Predictor.load(trained[0])
    nc = p.track(VIDEO, observed_views=1000, observed_age_days=1.0, days=(7.0, 20 * 365.0))
    assert any("video age" in n and "extrapolation" in n for n in nc.notes)


def test_live_uploads_of_a_store_dated_ahead_of_the_clock(trained, synthetic_df):
    p = Predictor.load(trained[0])
    ahead = pd.Timedelta(days=400)  # e.g. synth --now with a future date
    df = synthetic_df.assign(
        published_at=synthetic_df["published_at"] + ahead,
        fetched_at=synthetic_df["fetched_at"] + ahead,
    )
    young = df[(df["fetched_at"] - df["published_at"]) < pd.Timedelta(days=10)]
    channel = young["channel_id"].value_counts().index[0]
    out = live_uploads(p, df, channel, max_age_days=10)  # raised TrackInputError before
    assert len(out) > 0 and np.isfinite(out["median"]).all()
