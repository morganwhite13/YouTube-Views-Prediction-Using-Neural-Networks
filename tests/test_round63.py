"""Round 63: channel snapshots from before a video, blank snapshots, read-only opens."""

import pytest

from ytviews.features import add_channel_history
from ytviews.store import VideoStore, _utc_iso


def _channel(fetched_at, subscribers=1000, views=1_000_000, count=10):
    return {"channel_id": "C", "channel_title": "C", "subscribers": subscribers,
            "channel_views": views, "channel_video_count": count,
            "fetched_at": fetched_at}  # fmt: skip


def _video(vid, published, fetched, views):
    return {"video_id": vid, "channel_id": "C", "channel_title": "C", "title": vid,
            "published_at": published, "fetched_at": fetched, "views": views}  # fmt: skip


def test_a_video_newer_than_the_channels_last_snapshot_keeps_a_real_average(tmp_path):
    with VideoStore(tmp_path / "v.db") as store:
        store.upsert_channels([_channel("2025-01-01T00:00:00+00:00")])
        store.upsert_videos([_video("hit", "2025-03-01T00:00:00+00:00",
                                    "2025-03-05T00:00:00+00:00", 2_000_000)])  # fmt: skip
        df = add_channel_history(store.load_dataset())
    row = df.iloc[0]
    assert row["channel_avg_views"] == pytest.approx(100_000)  # 1M over the 10 earlier videos
    assert row["channel_video_count"] == 11  # the 10, then this one


def test_a_snapshot_with_no_numbers_is_not_stored(tmp_path):
    with VideoStore(tmp_path / "v.db") as store:
        store.upsert_channels([_channel("2025-01-01T00:00:00+00:00", None, None, None)])
        assert store.conn.execute("SELECT COUNT(*) FROM channel_stats").fetchone()[0] == 0


def test_a_store_opens_while_a_collection_job_holds_the_write_lock(tmp_path, monkeypatch):
    import sqlite3

    with VideoStore(tmp_path / "v.db") as store:
        store.upsert_channels([_channel("2025-01-01T00:00:00+00:00")])
    writer = sqlite3.connect(tmp_path / "v.db")
    writer.execute("BEGIN IMMEDIATE")  # what a running `collect` holds
    real = sqlite3.connect
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: real(*a, **{**k, "timeout": 0.1}))
    try:
        with VideoStore(tmp_path / "v.db") as store:  # used to fail: "database is locked"
            assert len(store.load_dataset()) == 0
    finally:
        writer.rollback()
        writer.close()


def test_a_missing_snapshot_time_is_refused():
    for bad in (None, ""):
        with pytest.raises(ValueError):
            _utc_iso(bad)
