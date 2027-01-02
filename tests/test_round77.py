"""Round 77: blank legacy channels, misdated legacy snapshots, refresh order under quota."""

import json
import sqlite3

import pytest

from ytviews import youtube
from ytviews.collect import collect_channels, refresh
from ytviews.store import VideoStore
from ytviews.youtube import QuotaExceeded, YouTubeClient


def _legacy(tmp_path, views, subs=1000):
    path = tmp_path / "old.json"
    path.write_text(json.dumps([{
        "videoId": "x1", "title": "t", "channelId": "UCx", "channelTitle": "C",
        "subscriberCount": subs, "categoryId": "20",
        "publishedAt": "2023-06-01T00:00:00Z", "views": views,
    }]))  # fmt: skip
    return path


def test_a_blank_legacy_channel_does_not_make_every_open_write(tmp_path):
    db = tmp_path / "d.db"
    with VideoStore(db) as store:  # v1 stored subscriberCount=0 on error: no snapshot
        store.import_legacy_json(_legacy(tmp_path, 10, subs=0), fetched_at="2023-12-01T00:00:00Z")
    db.chmod(0o444)
    try:
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        store = VideoStore.__new__(VideoStore)  # opening read-only must not need a write
        store.conn = conn
        store._migrate()  # raised "attempt to write a readonly database"
        conn.close()
    finally:
        db.chmod(0o644)


def test_a_misdated_legacy_snapshot_does_not_become_the_latest_count(tmp_path):
    with VideoStore(tmp_path / "d.db") as store:
        store.upsert_videos([{
            "video_id": "x1", "channel_id": "UCx", "title": "t",
            "published_at": "2023-06-01T00:00:00Z", "views": 1_000_000,
            "fetched_at": "2026-12-01T00:00:00+00:00",
        }])  # fmt: skip
        # a 2023 file checked out today: its mtime says now, its views say 2023
        store.import_legacy_json(_legacy(tmp_path, 50_000), fetched_at="2026-12-20T00:00:00Z")
        assert store.load_dataset().iloc[0]["views"] == 1_000_000
        # an honest later snapshot (more views) is still added
        store.import_legacy_json(_legacy(tmp_path, 2_000_000), fetched_at="2026-12-21T00:00:00Z")
        assert store.load_dataset().iloc[0]["views"] == 2_000_000


def test_a_refresh_cut_short_by_quota_carries_on_where_it_stopped(
    fake_youtube, tmp_path, monkeypatch
):
    with VideoStore(tmp_path / "d.db") as store:
        client = YouTubeClient(service=fake_youtube)
        collect_channels(client, store, ["UC1"], max_videos_per_channel=120)
        real, calls = client.videos, {"n": 0}

        def two_batches(ids):  # quota for two calls a run
            calls["n"] += 1
            if calls["n"] > 2:
                raise QuotaExceeded("out")
            return real(ids)

        client.videos = two_batches
        refreshed = []
        for day in ("2099-01-01", "2099-01-02"):
            monkeypatch.setattr(youtube, "utcnow_iso", lambda d=day: f"{d}T00:00:00+00:00")
            calls["n"] = 0
            with pytest.raises(QuotaExceeded):
                refresh(client, store)
            refreshed.append({
                r[0] for r in store.conn.execute(
                    "SELECT video_id FROM video_stats WHERE fetched_at LIKE ?", (f"{day}%",))
            })  # fmt: skip
        assert len(refreshed[0]) == 100
        missed = set(store.video_ids()) - refreshed[0]
        assert missed and missed <= refreshed[1]  # the next run starts with the 20 it missed
        # channels went first, so they were refreshed even though videos ran out
        assert store.conn.execute(
            "SELECT COUNT(*) FROM channel_stats WHERE fetched_at LIKE '2099-01-01%'"
        ).fetchone()[0] == 1  # fmt: skip
