"""Round 75: VideoInput rows for live and stored videos, and publish grids from a snapshot."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from ytviews.predictor import Predictor, VideoInput

NOW = datetime.now(timezone.utc)


def test_a_stored_history_gives_the_gap_as_its_newest_age():
    v = VideoInput(title="x", published_at=NOW - timedelta(days=30), recent_video_views=[10, 20],
                   recent_video_age_days=[2, 5], history_as_of_publish=True)  # fmt: skip
    assert v.to_row()["gap_days"] == pytest.approx(2.0)


def test_a_live_video_averages_only_earlier_uploads_without_its_own_views():
    # 5 videos, 10k views in all; the video (age 3 days, 6k views) and one later (1k) are listed
    v = VideoInput(title="x", published_at=NOW - timedelta(days=3), channel_video_count=5,
                   channel_total_views=10_000, recent_video_views=[1_000, 6_000, 2_000],
                   recent_video_age_days=[1, 3, 10])  # fmt: skip
    row = v.to_row()
    assert row["channel_video_count"] == 4  # the later upload isn't counted, as in training
    assert row["channel_avg_views"] == pytest.approx(3_000 / 3)


def test_a_channel_with_zero_views_has_an_average_of_zero():
    row = VideoInput(title="x", channel_video_count=3, channel_total_views=0.0).to_row()
    assert row["channel_avg_views"] == 0.0


def test_mismatched_history_lists_are_refused():
    with pytest.raises(ValueError, match="one age per upload"):
        VideoInput(title="x", recent_video_views=[1, 2, 3], recent_video_age_days=[1, 5]).to_row()


def test_a_grid_from_an_old_snapshot_counts_from_it(trained, monkeypatch):
    p = Predictor.load(trained[0])
    start = NOW - timedelta(days=3)  # the digest's window end: ages and counts are as of it
    v = VideoInput(title="x", subscribers=1e4, channel_video_count=10, channel_total_views=1e5,
                   recent_video_views=[1e3, 2e3], recent_video_age_days=[1, 8])  # fmt: skip
    seen = []
    real = Predictor.predict
    monkeypatch.setattr(
        Predictor, "predict", lambda self, vs: seen.extend(x.to_row() for x in vs) or real(self, vs)
    )
    grid = p.publish_times(v, start=start, days=2)
    assert len(grid) == 48
    # every slot is after the snapshot: a planned video (+1), its history whole
    assert {r["channel_video_count"] for r in seen} == {11.0}
    assert {r["hist_count"] for r in seen} == {2.0}


def test_a_naive_start_is_local_time_in_the_grid_zone(trained, monkeypatch):
    import time

    monkeypatch.setenv("TZ", "UTC")  # the server's zone: what a naive time used to be read in
    time.tzset()
    p = Predictor.load(trained[0])
    # 1am on Jan 5 in Los Angeles: the grid starts at the next local hour, 2am on Jan 5 (read
    # as 1am UTC, it was 5pm on Jan 4 there). Since round 131 the grid starts at the next
    # hour, not the next midnight.
    grid = p.publish_times(VideoInput(title="x"), "America/Los_Angeles",
                           start=datetime(2027, 1, 5, 1, 0), days=1)  # fmt: skip
    first = grid["published_at"].min()
    assert (first.date().isoformat(), first.hour) == ("2027-01-05", 2)
    assert np.isfinite(grid["median"]).all()
