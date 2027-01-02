"""Round 144: the SQLite store. A read in progress doesn't make a collection job's commit
fail; opening an older database while another process holds the lock doesn't fail a read;
snapshot times written with a space are normalised; an unreadable time doesn't make a video
look freshest; import-legacy survives one; later opens skip the full-table scan; a video
made public again keeps its first publish date; subscribers_at_publish is linear in channels;
`export --features` computes channel history from every snapshot."""

import json
import sqlite3

import numpy as np
import pandas as pd

from ytviews.store import VideoStore, subscribers_at_publish


def _rec(vid, views, fetched_at, published="2024-01-01T00:00:00+00:00", channel="UC1"):
    return {"video_id": vid, "channel_id": channel, "title": "t", "description": "", "tags": "",
            "category_id": "20", "published_at": published, "views": views,
            "fetched_at": fetched_at}  # fmt: skip


def test_a_read_in_progress_does_not_fail_a_commit(tmp_path, monkeypatch):
    import ytviews.store as store_mod

    db = tmp_path / "d.db"
    with VideoStore(db) as s:
        s.upsert_videos([_rec(f"v{i}", i, "2024-02-01T00:00:00+00:00") for i in range(50)])
    reader = VideoStore(db)
    cur = reader.conn.execute("SELECT * FROM video_stats")
    cur.fetchone()  # a read part way through holds its lock
    monkeypatch.setattr(store_mod, "BUSY_TIMEOUT_S", 0.5, raising=False)
    writer = sqlite3.connect(db, timeout=0.5)  # a second process, not waiting long
    writer.execute("INSERT INTO video_stats VALUES ('v1', '2024-03-01T00:00:00+00:00', 9, 0, 0)")
    writer.commit()  # was: database is locked
    writer.close()
    reader.close()


def test_opening_an_older_database_while_locked_still_reads(tmp_path, monkeypatch):
    import ytviews.store as store_mod

    db = tmp_path / "d.db"
    with VideoStore(db) as s:
        s.upsert_videos([_rec("a", 1, "2024-02-01T00:00:00+00:00")])
        s.conn.execute("ALTER TABLE videos DROP COLUMN is_short")  # as an older version made it
        s.conn.commit()
    monkeypatch.setattr(store_mod, "BUSY_TIMEOUT_S", 0.2, raising=False)
    holder = sqlite3.connect(db)
    holder.execute("BEGIN IMMEDIATE")  # a collection job mid-write
    holder.execute("INSERT INTO video_stats VALUES ('a', '2024-03-01T00:00:00+00:00', 2, 0, 0)")
    try:
        with VideoStore(db) as s:  # was: database is locked, from the migration's ALTER
            assert len(s.load_dataset()) == 1
    finally:
        holder.rollback()
        holder.close()
    with VideoStore(db) as s:  # once free, the column is added
        assert "is_short" in {r[1] for r in s.conn.execute("PRAGMA table_info(videos)")}


def test_times_written_with_a_space_are_normalised(tmp_path):
    db = tmp_path / "d.db"
    with VideoStore(db) as s:
        s.upsert_videos([_rec("c", 100, "2024-01-01T06:00:00+00:00")])
        s.conn.execute("INSERT INTO video_stats VALUES ('c', '2024-01-01 12:00:00+00:00', 200, "
                       "0, 0)")  # fmt: skip
        s.conn.execute("PRAGMA user_version = 0")
        s.conn.commit()
    with VideoStore(db) as s:
        assert s.load_dataset().iloc[0]["views"] == 200  # was 100: ' ' sorts before 'T'


def test_an_unreadable_time_does_not_look_freshest(tmp_path):
    with VideoStore(tmp_path / "d.db") as s:
        s.upsert_videos([_rec("a", 1, "2020-01-01T00:00:00+00:00"),
                         _rec("b", 1, "2026-01-01T00:00:00+00:00")])  # fmt: skip
        s.conn.execute("INSERT INTO video_stats VALUES ('a', 'NaT', 5, 0, 0)")
        s.conn.commit()
        assert s.video_ids_stalest_first() == ["a", "b"]  # was ['b', 'a']


def test_import_legacy_survives_an_unreadable_channel_time(tmp_path):
    path = tmp_path / "old.json"
    path.write_text(json.dumps([{"videoId": "v1", "title": "t", "channelId": "UC1",
                                 "categoryId": "20", "publishedAt": "2024-01-01T00:00:00Z",
                                 "views": 5_000, "subscriberCount": 100}]))  # fmt: skip
    with VideoStore(tmp_path / "d.db") as s:
        s.conn.execute("INSERT INTO channels (channel_id, fetched_at) VALUES ('UC1', 'NaT')")
        s.conn.commit()
        assert s.import_legacy_json(path, fetched_at="2024-01-15T00:00:00Z") == 1  # was ValueError


def test_later_opens_skip_the_scan(tmp_path):
    db = tmp_path / "d.db"
    with VideoStore(db) as s:
        s.upsert_videos([_rec("a", 1, "2024-02-01T00:00:00+00:00")])
    statements = []
    real = sqlite3.connect

    def spy(*a, **k):
        conn = real(*a, **k)
        conn.set_trace_callback(statements.append)
        return conn

    import ytviews.store as store_mod

    orig = store_mod.sqlite3.connect
    store_mod.sqlite3.connect = spy
    try:
        VideoStore(db).close()
    finally:
        store_mod.sqlite3.connect = orig
    assert not [q for q in statements if "GLOB" in q]  # was a scan of every table on each open


def test_a_video_made_public_again_keeps_its_first_publish_date(tmp_path):
    with VideoStore(tmp_path / "d.db") as s:
        s.upsert_videos([_rec("a", 500_000, "2024-03-01T00:00:00+00:00")])
        s.upsert_videos([_rec("a", 510_000, "2024-05-10T00:00:00+00:00",
                              published="2024-05-01T00:00:00Z")])  # fmt: skip
        df = s.load_dataset(all_snapshots=True)
        assert (df["fetched_at"] > df["published_at"]).all()  # was: the March one before it


def test_subscribers_at_publish_on_any_index():
    # each channel's rows are now found once (positions), not by a scan per channel: the
    # estimates must not depend on the frame's index
    snaps = pd.DataFrame({"channel_id": ["c", "c", "d", "d"], "subscribers": [100.0, 200.0] * 2,
                          "channel_fetched_at": pd.to_datetime(["2024-01-01", "2024-06-01"] * 2,
                                                               utc=True)})  # fmt: skip
    df = pd.DataFrame({"channel_id": ["d", "c", "x", "c"], "subscribers": [150.0, 150, 5, None],
                       "published_at": pd.to_datetime(["2024-01-01", "2024-06-01", "2024-03-01",
                                                       "2024-03-01"], utc=True)})  # fmt: skip
    plain = subscribers_at_publish(df, snaps)
    shuffled = subscribers_at_publish(df.set_axis([30, 10, 20, 0]), snaps)
    assert plain.tolist()[:3] == [100.0, 200.0, 5.0] and np.isnan(plain.iloc[3])
    assert np.array_equal(shuffled.to_numpy(), plain.to_numpy(), equal_nan=True)


def test_export_features_use_every_snapshot(tmp_path, synthetic_db):
    from typer.testing import CliRunner

    from ytviews.cli import app
    from ytviews.features import add_channel_history, numeric_frame

    out = tmp_path / "f.csv"
    r = CliRunner().invoke(app, ["export", str(out), "--db", str(synthetic_db), "--features"])
    assert r.exit_code == 0, r.output
    got = pd.read_csv(out).set_index("video_id")
    assert got.index.is_unique
    with VideoStore(synthetic_db) as s:
        full = add_channel_history(s.load_dataset(all_snapshots=True))
    full = full.join(numeric_frame(full).add_prefix("f_"))
    latest = full.loc[full.groupby("video_id")["fetched_at"].idxmax()].set_index("video_id")
    cols = [c for c in got if c.startswith("f_") and "hist" in c]
    assert cols
    for c in cols:  # as training computes them, not from the latest snapshots alone
        assert np.allclose(got[c].to_numpy(float), latest.loc[got.index, c].to_numpy(float),
                           equal_nan=True), c  # fmt: skip
