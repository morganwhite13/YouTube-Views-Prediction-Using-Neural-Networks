"""Round 101: the early-views forecast's near-term range, its youngest age, its publish time,
and the notes it passes on."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from ytviews.predictor import Predictor, VideoInput

NOW = datetime(2030, 6, 1, 12, tzinfo=timezone.utc)
VIDEO = VideoInput(title="I Survived 100 Days in Minecraft", subscribers=100_000, as_of=NOW)


@pytest.fixture(scope="module")
def p(trained):
    return Predictor.load(trained[0])


def test_a_fixed_width_range_ramps_in_near_term_too(p, monkeypatch):
    # fewer than 2.5 x MIN_PAIRS pairs: a fixed residual range and no scaled one
    nc = {"form": "ramp", "a": 0.0, "b": 1.0, "c": 0.0, "resid_q": [-0.5, 0.5],
          "n_pairs": 30, "calibrated": True}  # fmt: skip
    monkeypatch.setitem(p.meta, "nowcast", nc)
    f = p.track(VIDEO, 10_000, 1.0, days=(1.05, 30)).forecast
    near, far = f.iloc[0], f.iloc[1]
    assert np.log(near["high"] / near["median"]) < 0.15  # was 0.5: as wide as months ahead
    assert np.log(far["high"] / far["median"]) == pytest.approx(0.5, abs=0.01)


def test_views_under_an_hour_old_are_refused(p):
    with pytest.raises(ValueError, match="an hour"):  # was "behind pace" vs the 1-hour value
        p.track(VIDEO, 500, 0.25 / 24)


def test_a_publish_time_after_the_views_were_counted_is_refused(p):
    planned = VideoInput(**{**VIDEO.__dict__, "published_at": NOW + timedelta(hours=1)})
    with pytest.raises(ValueError, match="not in the past"):  # was scored as a planned upload
        p.track(planned, 5_000, 2.0)


def test_input_notes_reach_the_forecast(p):
    hist = VideoInput(**{**VIDEO.__dict__, "recent_video_views": [2e6, 5e3]})  # no ages
    nc = p.track(hist, 5_000, 2.0)
    assert any("without their ages" in n for n in nc.notes)  # was dropped
