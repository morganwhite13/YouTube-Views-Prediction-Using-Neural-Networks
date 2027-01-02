"""Round 93: a video's own success stays out of its channel inputs; counts and averages that
don't fit are unknown, not 0."""

import numpy as np
import pandas as pd
import pytest

from ytviews.features import add_channel_history
from ytviews.store import VideoStore


def _channel(store, at, subs, views, count):
    store.upsert_channels([{"channel_id": "UCa", "channel_title": "A", "subscribers": subs,
                            "channel_views": views, "channel_video_count": count,
                            "fetched_at": at}])  # fmt: skip


def _video(store, vid, published, fetched, views):
    store.upsert_videos([{"video_id": vid, "channel_id": "UCa", "title": vid, "category_id": "20",
                          "published_at": published, "fetched_at": fetched, "views": views,
                          "duration_s": 600}])  # fmt: skip


def _rows(store):
    return add_channel_history(store.load_dataset(all_snapshots=True)).set_index("video_id")


def test_a_later_channel_snapshot_does_not_count_the_videos_own_later_views(tmp_path):
    with VideoStore(tmp_path / "d.db") as store:
        _channel(store, "2030-01-06T00:00:00Z", 1100, 16_000, 6)  # after it went up
        _video(store, "viral", "2030-01-05T00:00:00Z", "2030-01-10T00:00:00Z", 10_000)
        # a day after its last snapshot (so the nearest one): it had 1M views by then
        _channel(store, "2030-01-11T00:00:00Z", 9000, 1_016_000, 6)
        avg = _rows(store).loc["viral", "channel_avg_views"]
    # the nearest snapshot (11 Jan) holds a day of growth that can't be subtracted: unknown,
    # where it gave ~200k ("the other videos" got the viral video's own views)
    assert np.isnan(avg)


def test_subscribers_between_snapshots_rise_no_faster_than_the_growth_cap(tmp_path):
    with VideoStore(tmp_path / "d.db") as store:
        _channel(store, "2030-01-01T00:00:00Z", 1_000, 50_000, 5)
        _video(store, "a", "2030-01-04T00:00:00Z", "2030-01-30T00:00:00Z", 900_000)
        _channel(store, "2030-01-14T00:00:00Z", 200_000, 950_000, 6)  # after it went viral
        _channel(store, "2030-01-30T00:00:00Z", 210_000, 960_000, 6)
        rows = store.load_dataset(all_snapshots=True).set_index("video_id")
        subs = rows.loc["a", "subscribers"]
    assert subs == pytest.approx(1_000 * 2 ** (3 / 30), rel=0.01)  # was ~5,000 (interpolated)


def test_the_count_at_publish_includes_uploads_since_an_old_channel_snapshot(tmp_path):
    with VideoStore(tmp_path / "d.db") as store:
        _channel(store, "2030-01-01T00:00:00Z", 1000, 50_000, 10)
        _video(store, "A", "2030-02-01T00:00:00Z", "2030-03-02T00:00:00Z", 500)
        _video(store, "B", "2030-03-01T00:00:00Z", "2030-03-02T00:00:00Z", 500)
        rows = _rows(store)
    assert rows.loc["A", "channel_video_count"] == 11
    assert rows.loc["B", "channel_video_count"] == 12  # was 11, like A


def test_totals_that_do_not_fit_give_an_unknown_average_not_zero(tmp_path):
    with VideoStore(tmp_path / "d.db") as store:
        _channel(store, "2030-01-03T00:00:00Z", 1000, 50_000, 5)  # 2 days after the upload
        _video(store, "v", "2030-01-01T00:00:00Z", "2030-02-01T00:00:00Z", 2_000_000)
        avg = _rows(store).loc["v", "channel_avg_views"]
    assert np.isnan(avg)  # was exactly 0: "the other videos get no views"


def test_the_synthetic_inputs_are_unchanged(synthetic_df):
    rows = add_channel_history(synthetic_df)
    assert rows["channel_avg_views"].notna().mean() > 0.9  # one snapshot per channel there
    assert (pd.to_numeric(rows["channel_avg_views"]) > 0).mean() > 0.9
