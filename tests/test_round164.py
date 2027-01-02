"""Round 164: the store. A legacy import never overwrites a snapshot of the same time; a
real fetch beside a misdated legacy snapshot replaces it; an old database missing newer
tables opens read-only; a WAL file on a read-only mount opens."""

import json
import sqlite3

import ytviews.store as store_mod
from ytviews.store import VideoStore

WHEN = "2024-03-01T00:00:00+00:00"


def _video(views, fetched_at, **kw):
    base = {"video_id": "v1", "channel_id": "UC1", "title": "t", "views": views,
            "published_at": "2018-01-01T00:00:00+00:00", "fetched_at": fetched_at}  # fmt: skip
    return base | kw


def _legacy(tmp_path, views, name="a.json"):
    path = tmp_path / name
    rec = {"videoId": "v1", "channelId": "UC1", "title": "t", "views": views,
           "publishedAt": "2018-01-01T00:00:00Z"}  # fmt: skip
    path.write_text(json.dumps([rec]))
    return path


def _snapshots(store):
    query = "SELECT fetched_at, views, likes FROM video_stats ORDER BY fetched_at"
    return store.conn.execute(query).fetchall()


def test_a_legacy_import_keeps_a_snapshot_of_the_same_time(tmp_path):
    with VideoStore(tmp_path / "s.db") as s:
        s.upsert_videos([_video(500, WHEN, likes=40, comments=7)], source="api")
        s.import_legacy_json(_legacy(tmp_path, 100), fetched_at=WHEN)
        assert _snapshots(s) == [(WHEN, 500, 40)]  # was: (100, None)


def test_a_real_fetch_replaces_a_legacy_snapshot_beside_it(tmp_path):
    with VideoStore(tmp_path / "s.db") as s:
        s.import_legacy_json(_legacy(tmp_path, 100), fetched_at=WHEN)
        s.upsert_videos([_video(9_000_000, "2024-03-01T00:03:00+00:00", likes=5)],
                        source="refresh")  # fmt: skip
        assert [v for _, v, _ in _snapshots(s)] == [9_000_000]  # was: the 100 kept


def test_an_old_database_missing_newer_tables_opens_read_only(tmp_path, monkeypatch):
    db = tmp_path / "old.db"
    with VideoStore(db) as s:
        s.upsert_videos([_video(100, WHEN)], source="api")
        s.conn.execute("DROP TABLE plans")
        s.conn.commit()
    real = sqlite3.connect
    monkeypatch.setattr(store_mod.sqlite3, "connect",
                        lambda p, timeout=5, **k: real(f"file:{p}?mode=ro", uri=True,
                                                       timeout=timeout)
                        if not k else real(p, timeout=timeout, **k))  # fmt: skip
    with VideoStore(db) as s:  # was: "attempt to write a readonly database"
        assert s.counts()["videos"] == 1


def test_a_wal_file_that_cannot_be_opened_is_read_immutable(tmp_path, monkeypatch):
    db = tmp_path / "wal.db"
    with VideoStore(db) as s:
        s.upsert_videos([_video(100, WHEN)], source="api")
    real = sqlite3.connect

    class NoShm:  # a read-only mount: no -shm beside the file, and none can be made
        def execute(self, *a, **k):
            raise sqlite3.OperationalError("unable to open database file")

        def close(self):
            pass

    monkeypatch.setattr(store_mod.sqlite3, "connect",
                        lambda p, timeout=5, **k: real(p, timeout=timeout, **k) if k
                        else NoShm())  # fmt: skip
    with VideoStore(db) as s:  # was: the error
        assert s.counts()["videos"] == 1
