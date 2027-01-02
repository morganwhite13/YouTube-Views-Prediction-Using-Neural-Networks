"""Round 94: the synthetic channels have a snapshot from the previous refresh too, as a real
store does, so the multi-snapshot channel inputs are exercised in training."""

from datetime import datetime, timedelta, timezone

import pandas as pd

from ytviews import synthetic
from ytviews.synthetic import generate_records

NOW = datetime(2030, 6, 1, tzinfo=timezone.utc)
PREVIOUS_REFRESH_DAYS = getattr(synthetic, "PREVIOUS_REFRESH_DAYS", 45.0)


def _channels(**kwargs):
    videos, channels = generate_records(n_channels=8, now=NOW, seed=3, **kwargs)
    return pd.DataFrame(videos), pd.DataFrame(channels)


def test_each_channel_also_has_its_previous_refresh():
    videos, channels = _channels()
    assert (channels.groupby("channel_id").size() == 2).all()  # was 1
    prev_at = (NOW - timedelta(days=PREVIOUS_REFRESH_DAYS)).isoformat()
    for cid, g in channels.groupby("channel_id"):
        prev, cur = g.sort_values("fetched_at").iloc[0], g.sort_values("fetched_at").iloc[1]
        assert prev["fetched_at"] == prev_at and cur["fetched_at"] == NOW.isoformat()
        assert prev["channel_views"] < cur["channel_views"]
        out_then = videos[(videos["channel_id"] == cid) & (videos["fetched_at"] == prev_at)]
        # it counts the uploads out by then (the current one also counts uploads too new to
        # have a snapshot yet), and their views then
        assert cur["channel_video_count"] - prev["channel_video_count"] >= (
            videos.loc[videos["channel_id"] == cid, "video_id"].nunique()
            - out_then["video_id"].nunique()
        )
        assert prev["channel_views"] == int(out_then["views"].sum() * 1.5)


def test_one_snapshot_means_one_channel_snapshot():
    _, channels = _channels(snapshots=1)
    assert (channels.groupby("channel_id").size() == 1).all()
