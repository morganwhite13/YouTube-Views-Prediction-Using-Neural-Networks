"""Round 127: timestamps older versions stored with offsets are rewritten in UTC, so the
latest snapshot is the latest; a legacy snapshot with more views than a later one is left
out; a channel that has hidden its subscriber count isn't given an estimate."""

import json

import pandas as pd

from ytviews.store import VideoStore, subscribers_at_publish


def _video(store, fetched, views):
    store.upsert_videos([{"video_id": "v1", "channel_id": "UCx", "title": "t",
                          "published_at": "2024-01-01T00:00:00Z", "views": views,
                          "fetched_at": fetched}])  # fmt: skip


def test_old_offsets_are_rewritten_in_utc(tmp_path):
    db = tmp_path / "d.db"
    with VideoStore(db) as store:
        _video(store, "2024-02-02T22:00:00+00:00", 7)
        _video(store, "2024-01-20T00:00:00+00:00", 3)
        # as an older version stored a user-typed time: 20:00 UTC, earlier than 22:00
        store.conn.execute("UPDATE video_stats SET fetched_at = '2024-02-03T01:00:00+05:00' "
                           "WHERE views = 3")  # fmt: skip
        store.conn.execute("UPDATE video_stats SET views = 5 WHERE views = 3")
        store.conn.execute("PRAGMA user_version = 0")  # round 144: as an older version left it
        store.conn.commit()
    with VideoStore(db) as store:
        assert store.load_dataset().iloc[0]["views"] == 7  # was 5: the text sorted later
        times = [r[0] for r in store.conn.execute("SELECT fetched_at FROM video_stats")]
        assert all(t.endswith("+00:00") for t in times) and len(times) == 2


def test_an_unreadable_time_is_not_the_latest(tmp_path):
    with VideoStore(tmp_path / "d.db") as store:
        _video(store, "2024-02-02T22:00:00+00:00", 7)
        store.conn.execute("INSERT INTO video_stats (video_id, fetched_at, views) "
                           "VALUES ('v1', 'NaT', 9)")  # fmt: skip
        store.conn.commit()
        assert store.load_dataset().iloc[0]["views"] == 7  # was: the video dropped


def test_a_legacy_snapshot_above_a_later_one_is_left_out(tmp_path):
    path = tmp_path / "old.json"
    path.write_text(json.dumps([{"videoId": "v1", "title": "t", "channelId": "UCx",
                                 "categoryId": "20", "publishedAt": "2024-01-01T00:00:00Z",
                                 "views": 5_000}]))  # fmt: skip
    with VideoStore(tmp_path / "d.db") as store:
        _video(store, "2024-06-01T00:00:00+00:00", 1_000)
        store.import_legacy_json(path, fetched_at="2024-01-15T00:00:00Z")  # misdated
        views = [r[0] for r in store.conn.execute("SELECT views FROM video_stats")]
        assert views == [1_000]  # was [5000, 1000]: views falling over time


def test_a_hidden_count_stays_unknown():
    snaps = pd.DataFrame({"channel_id": ["c", "c"], "subscribers": [100.0, 200.0],
                          "channel_fetched_at": pd.to_datetime(["2024-01-01", "2024-03-01"],
                                                               utc=True)})  # fmt: skip
    df = pd.DataFrame(
        {
            "channel_id": ["c", "c"],
            "subscribers": [float("nan"), 200.0],
            "published_at": pd.to_datetime(["2024-04-28", "2024-02-01"], utc=True),
        }
    )
    out = subscribers_at_publish(df, snaps)
    assert pd.isna(out.iloc[0]) and 100 < out.iloc[1] < 200  # was 391 for the hidden one


def test_channel_times_are_stored_in_utc_and_a_read_only_store_opens(tmp_path):
    import sqlite3

    db = tmp_path / "d.db"
    with VideoStore(db) as store:
        store.upsert_channels([{"channel_id": "UCx", "fetched_at": "2023-12-01T00:00:00Z"}])
        (t,) = store.conn.execute("SELECT fetched_at FROM channels").fetchone()
        assert t.endswith("+00:00")  # was "Z": rewritten (a write) on every open
        store.conn.execute("UPDATE channels SET fetched_at = '2023-12-01T05:00:00+05:00'")
        store.conn.commit()
    db.chmod(0o444)
    try:
        store = VideoStore.__new__(VideoStore)
        store.conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        store._migrate()  # an old-format time in a read-only store: no write needed to open
        store.conn.close()
    finally:
        db.chmod(0o644)
