"""Round 79: nowcast clocks and near ranges; digest calibration note and past sizes."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from ytviews import digest
from ytviews.nowcast import RAMP, track
from ytviews.predictor import Predictor, VideoInput

NC = {"form": RAMP, "a": 0.0, "b": 0.8, "c": 0.0, "spread": [0.25, 0.05],
      "resid_qz": [-1.3, 1.3], "calibrated": True}  # fmt: skip


def test_a_live_video_from_a_snapshot_is_dated_by_the_snapshot(trained):
    p = Predictor.load(trained[0])
    p.meta["nowcast"] = NC
    as_of = datetime(2026, 11, 1, tzinfo=timezone.utc)
    v = VideoInput(title="x", subscribers=20_000, as_of=as_of, recent_video_views=[1e3, 2e3],
                   recent_video_age_days=[5.0, 12.0])  # fmt: skip
    dated = track(p, v.__class__(**{**v.__dict__, "published_at": as_of - timedelta(days=2)}),
                  5000, 2)  # fmt: skip
    undated = track(p, v, 5000, 2)  # was dated by today's clock: after as_of, a planned upload
    assert undated.expected_views == pytest.approx(dated.expected_views, rel=1e-6)


def test_a_forecast_hours_ahead_has_a_narrow_range(trained):
    p = Predictor.load(trained[0])
    p.meta["nowcast"] = NC
    f = track(p, VideoInput(title="x", subscribers=20_000), 5000, 10, days=(10.1,)).forecast
    assert (f["high"] / f["low"]).iloc[0] < 1.1  # was about 1.9 (+-0.33 in log views)
    far = track(p, VideoInput(title="x", subscribers=20_000), 5000, 10, days=(30,)).forecast
    assert (far["high"] / far["low"]).iloc[0] > 1.5  # further out: the fitted width


def _channel(df):
    return df.groupby("channel_id")["video_id"].nunique().idxmax()


def test_the_digest_says_when_forecasts_are_uncalibrated(trained, synthetic_df):
    p = Predictor.load(trained[0])
    p.meta["nowcast"] = {**NC, "calibrated": False}
    channel = _channel(synthetic_df)
    rows = synthetic_df[synthetic_df["channel_id"] == channel]
    end = rows["fetched_at"].max()
    new = rows.sort_values("fetched_at").iloc[[-1]].assign(
        video_id="new", title="Fresh upload", views=500.0,
        published_at=end - pd.Timedelta(days=2), fetched_at=end)  # fmt: skip
    text = digest.weekly_digest(p, pd.concat([synthetic_df, new]), channel, days=7)
    assert "| Fresh upload |" in text
    assert "assume each upload keeps its current pace" in text


def test_a_past_digest_uses_subscribers_from_on_or_before_its_end(trained, synthetic_df,
                                                                  monkeypatch):  # fmt: skip
    p = Predictor.load(trained[0])
    channel = _channel(synthetic_df)
    rows = synthetic_df[synthetic_df["channel_id"] == channel].copy()
    end = rows["fetched_at"].max()
    rows["channel_fetched_at"] = end - pd.Timedelta(days=20)
    rows["subscribers_at_fetch"] = 100_000.0
    rows["subscribers"] = 150_000.0  # interpolated towards the later snapshot below
    late = rows.tail(1).assign(fetched_at=end + pd.Timedelta(days=30),
                               channel_fetched_at=end + pd.Timedelta(days=30),
                               subscribers_at_fetch=200_000.0)  # fmt: skip
    seen = {}

    def capture(predictor, df, *a, **kw):
        seen["subscribers"] = df["subscribers"].to_numpy(float)
        raise RuntimeError("captured")

    monkeypatch.setattr(digest, "outliers", capture)
    with pytest.raises(RuntimeError, match="captured"):
        digest.weekly_digest(p, pd.concat([rows, late]), channel, end=end)
    assert np.allclose(seen["subscribers"], 100_000.0)  # was 150,000: growth after the period
