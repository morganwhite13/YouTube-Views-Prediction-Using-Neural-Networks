"""SQLite storage for collected videos, channels and view-count snapshots.

Every time a video's statistics are fetched a new row is appended to ``video_stats``. Collecting
the same videos again later therefore builds up *growth curves*, which the model can learn from
because the exact age of the video at each observation is known.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Snapshots of a video closer together than this are one collection run (a video on several
# trending charts, a refresh straight after a collect): the first is kept.
SAME_RUN_SECONDS = 600

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    video_id TEXT PRIMARY KEY,
    channel_id TEXT,
    channel_title TEXT,
    title TEXT,
    description TEXT,
    tags TEXT,
    category_id TEXT,
    published_at TEXT,
    default_language TEXT,
    live_broadcast TEXT,
    duration_s REAL,
    definition TEXT,
    caption INTEGER,
    thumbnail_url TEXT,
    source TEXT
);
CREATE TABLE IF NOT EXISTS video_stats (
    video_id TEXT NOT NULL,
    fetched_at TEXT NOT NULL,
    views INTEGER,
    likes INTEGER,
    comments INTEGER,
    PRIMARY KEY (video_id, fetched_at)
);
CREATE TABLE IF NOT EXISTS channels (
    channel_id TEXT PRIMARY KEY,
    channel_title TEXT,
    country TEXT,
    channel_published_at TEXT,
    subscribers INTEGER,
    channel_views INTEGER,
    channel_video_count INTEGER,
    uploads_playlist TEXT,
    fetched_at TEXT
);
-- Channel statistics at every fetch, so each video snapshot can use the channel's size at
-- that time rather than its latest.
CREATE TABLE IF NOT EXISTS channel_stats (
    channel_id TEXT NOT NULL,
    fetched_at TEXT NOT NULL,
    subscribers INTEGER,
    channel_views INTEGER,
    channel_video_count INTEGER,
    PRIMARY KEY (channel_id, fetched_at)
);
CREATE INDEX IF NOT EXISTS idx_videos_channel ON videos(channel_id);
-- Videos a refresh asked for and got nothing back (deleted, private, views hidden): when.
CREATE TABLE IF NOT EXISTS video_checks (
    video_id TEXT PRIMARY KEY,
    checked_at TEXT NOT NULL
);
-- When a channel's uploads were last collected (channel stats alone don't count).
CREATE TABLE IF NOT EXISTS channel_uploads (
    channel_id TEXT PRIMARY KEY,
    collected_at TEXT NOT NULL
);
-- Plans recorded with `ytviews plan --record`, linked to the video once it is collected.
CREATE TABLE IF NOT EXISTS plans (
    plan_id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    channel_id TEXT,
    draft_title TEXT NOT NULL,
    video_json TEXT NOT NULL,          -- the recommended VideoInput (VideoInput.to_json)
    trajectory_json TEXT,              -- its predicted range by age when it was planned
    age_days REAL NOT NULL,
    predicted_low REAL, predicted_median REAL, predicted_high REAL,
    model TEXT,
    video_id TEXT                      -- the published video, once linked
);
"""

VIDEO_COLUMNS = [
    "video_id", "channel_id", "channel_title", "title", "description", "tags", "category_id",
    "published_at", "default_language", "live_broadcast", "duration_s", "definition", "caption",
    "thumbnail_url", "source",
]  # fmt: skip
CHANNEL_COLUMNS = [
    "channel_id", "channel_title", "country", "channel_published_at", "subscribers",
    "channel_views", "channel_video_count", "uploads_playlist", "fetched_at",
]  # fmt: skip


# How long a write waits for another process's lock (a long read, another collection job)
BUSY_TIMEOUT_S = 60
# PRAGMA user_version once every stored time is UTC ISO text: later opens skip the full scan
TIMES_NORMALISED = 1
# a stored time exactly as _utc_iso writes it (a space separator, "Z" or another offset is not)
_UTC_GLOB = "????-??-??T??:??:??*+00:00"


class VideoStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, timeout=BUSY_TIMEOUT_S)
        try:
            self.conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchall()
        except sqlite3.OperationalError:
            # a WAL file on a read-only mount (a collection host's copy in a container) can't
            # be opened without creating its -shm beside it: read it as it is, unchanging
            self.conn.close()
            self.conn = sqlite3.connect(
                f"{self.path.resolve().as_uri()}?mode=ro&immutable=1", uri=True,
                timeout=BUSY_TIMEOUT_S,
            )  # fmt: skip
        # WAL: readers don't block a collection job's commit, nor it them (it stays set in the
        # file). A read-only file or one locked right now: the rollback journal, as before.
        with contextlib.suppress(sqlite3.OperationalError):
            self.conn.execute("PRAGMA journal_mode=WAL")
        try:
            self.conn.executescript(SCHEMA)
        except sqlite3.OperationalError:
            self._temporary_schema()
        self._migrate()

    def _temporary_schema(self) -> None:
        """A read-only (or locked) database made before some tables existed: those tables as
        empty temporary ones, so reads work (the next open that can write creates them)."""
        have = {r[0] for r in self.conn.execute("SELECT name FROM sqlite_master")}
        for stmt in SCHEMA.split(";"):
            words = stmt.split()
            if words[:5] == ["CREATE", "TABLE", "IF", "NOT", "EXISTS"] and words[5] not in have:
                self.conn.execute(stmt.replace("CREATE TABLE", "CREATE TEMP TABLE", 1))

    def _migrate(self) -> None:
        """Add columns introduced after a database was first created. Each step that writes
        is skipped while the file is read-only or locked (the next open that can write does it):
        a read must not fail because a collection job holds the lock."""
        cols = {r[1] for r in self.conn.execute("PRAGMA table_info(videos)")}
        if "is_short" not in cols:  # 1 = Short, 0 = not, NULL = not checked yet
            with contextlib.suppress(sqlite3.OperationalError), self.conn:
                self.conn.execute("ALTER TABLE videos ADD COLUMN is_short INTEGER")
        plan_cols = {r[1] for r in self.conn.execute("PRAGMA table_info(plans)")}
        if plan_cols and "trajectory_json" not in plan_cols:
            with contextlib.suppress(sqlite3.OperationalError), self.conn:
                self.conn.execute("ALTER TABLE plans ADD COLUMN trajectory_json TEXT")
        # Databases from before channel_stats existed: their one stored row per channel is its
        # only known snapshot.
        # Only written when needed: opening a store for reading must not take a write lock (a
        # read-only file, or a collection job holding the lock, would make every command fail).
        # (a row with every count blank, as a v1 import can leave, is no snapshot: it would
        # qualify on every open and make each one write)
        # fmt: off
        missing = "FROM channels WHERE fetched_at IS NOT NULL AND channel_id NOT IN " \
                  "(SELECT DISTINCT channel_id FROM channel_stats) AND (subscribers IS NOT " \
                  "NULL OR channel_views IS NOT NULL OR channel_video_count IS NOT NULL)"
        # fmt: on
        if self.conn.execute(f"SELECT EXISTS (SELECT 1 {missing})").fetchone()[0]:
            with contextlib.suppress(sqlite3.OperationalError), self.conn:
                self.conn.execute(
                    "INSERT OR IGNORE INTO channel_stats SELECT channel_id, fetched_at, "
                    f"subscribers, channel_views, channel_video_count {missing}"
                )
        self._normalise_times()

    # tables whose fetched_at older versions stored as given (an offset, a "Z", no zone)
    _TIMED = ("video_stats", "channel_stats", "channels")

    def _normalise_times(self) -> None:
        """Rewrite timestamps older versions stored as given into UTC ISO text, once: latest
        snapshots are picked by MAX(fetched_at) on the text, which orders mixed offsets wrongly.
        Two rows that turn out to be the same instant are one snapshot: the UTC one is kept.
        Unreadable values are left (load_dataset skips them). Done once: user_version records
        it, so later opens don't scan every snapshot."""
        if self.conn.execute("PRAGMA user_version").fetchone()[0] >= TIMES_NORMALISED:
            return
        stale = " UNION ALL ".join(
            f"SELECT 1 FROM {t} WHERE fetched_at IS NOT NULL AND fetched_at NOT GLOB "
            f"'{_UTC_GLOB}' AND julianday(fetched_at) IS NOT NULL"
            for t in self._TIMED
        )
        # read-only, or locked by a collection job: next time
        with contextlib.suppress(sqlite3.OperationalError):
            if self.conn.execute(f"SELECT EXISTS ({stale})").fetchone()[0]:
                self._rewrite_times()
            with self.conn:
                self.conn.execute(f"PRAGMA user_version = {TIMES_NORMALISED}")

    def _rewrite_times(self) -> None:
        with self.conn:
            for table in self._TIMED:
                rows = self.conn.execute(
                    f"SELECT rowid, fetched_at FROM {table} WHERE fetched_at IS NOT NULL AND "
                    f"fetched_at NOT GLOB '{_UTC_GLOB}'"
                ).fetchall()
                for rowid, value in rows:
                    try:
                        utc = _utc_iso(value)
                    except ValueError:
                        continue
                    done = self.conn.execute(
                        f"UPDATE OR IGNORE {table} SET fetched_at = ? WHERE rowid = ?",
                        (utc, rowid),
                    ).rowcount
                    if not done:  # the same instant is already stored in UTC
                        self.conn.execute(f"DELETE FROM {table} WHERE rowid = ?", (rowid,))

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> VideoStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ writes
    def upsert_videos(
        self, records: Iterable[dict[str, Any]], source: str = "", *, keep_existing: bool = False
    ) -> int:
        """Store videos and add a statistics snapshot for each.

        ``keep_existing`` leaves the metadata of videos already stored alone and only adds the
        snapshot; used for sparse sources (v1 caches) that would otherwise erase richer data.
        """
        n = 0
        # published_at keeps the earliest: a video made private and public again gets a new
        # publishedAt, and every earlier snapshot would then be from before it was published
        earliest = (
            "published_at=CASE WHEN julianday(videos.published_at) IS NULL OR "
            "julianday(excluded.published_at) < julianday(videos.published_at) "
            "THEN excluded.published_at ELSE videos.published_at END"
        )
        conflict = (
            "ON CONFLICT(video_id) DO NOTHING"
            if keep_existing
            else "ON CONFLICT(video_id) DO UPDATE SET "
            + ",".join(
                earliest if c == "published_at" else f"{c}=excluded.{c}"
                for c in VIDEO_COLUMNS
                if c != "source"
            )
        )
        with self.conn:
            for rec in records:
                if rec.get("views") is None:  # views hidden / unavailable: useless as a target
                    continue
                row = {c: rec.get(c) for c in VIDEO_COLUMNS}
                row["source"] = rec.get("source") or source
                self.conn.execute(
                    f"INSERT INTO videos ({','.join(VIDEO_COLUMNS)}) "
                    f"VALUES ({','.join('?' * len(VIDEO_COLUMNS))}) " + conflict,
                    [row[c] for c in VIDEO_COLUMNS],
                )
                when = _utc_iso(rec["fetched_at"])
                near = (
                    "FROM video_stats WHERE video_id = ? AND fetched_at != ? AND "
                    "ABS(julianday(fetched_at) - julianday(?)) * 86400 < ?"
                )
                args = (rec["video_id"], when, when, SAME_RUN_SECONDS)
                if self.conn.execute("SELECT 1 " + near, args).fetchone():
                    # one snapshot per collection run (several charts, a refresh straight after
                    # a collect): repeats would weight it in training. But a legacy import is
                    # stamped with its file's time (often "now" after a copy): a real fetch
                    # beside it replaces it, or the old count would stay the latest
                    legacy = str(self.conn.execute(
                        "SELECT source FROM videos WHERE video_id = ?", (rec["video_id"],)
                    ).fetchone()[0] or "").startswith("legacy:")  # fmt: skip
                    if keep_existing or not legacy:
                        n += 1
                        continue
                    self.conn.execute("DELETE " + near, args)
                # a legacy import (keep_existing) never overwrites a snapshot of the same time:
                # files imported with one --fetched-at, or sharing a checkout's mtime, would
                # each replace the last one's, and a richer API snapshot too
                verb = "INSERT OR IGNORE" if keep_existing else "INSERT OR REPLACE"
                self.conn.execute(
                    verb + " INTO video_stats VALUES (?,?,?,?,?)",
                    (
                        rec["video_id"],
                        when,
                        rec["views"],
                        rec.get("likes"),
                        rec.get("comments"),
                    ),
                )
                n += 1
        return n

    def upsert_channels(self, records: Iterable[dict[str, Any]]) -> int:
        n = 0
        with self.conn:
            for rec in records:
                self.conn.execute(
                    f"INSERT OR REPLACE INTO channels ({','.join(CHANNEL_COLUMNS)}) "
                    f"VALUES ({','.join('?' * len(CHANNEL_COLUMNS))})",
                    # fetched_at in UTC, as everywhere (see _normalise_times)
                    [_utc_iso(rec[c]) if c == "fetched_at" and rec.get(c) else rec.get(c)
                     for c in CHANNEL_COLUMNS],
                )  # fmt: skip
                stats = ("subscribers", "channel_views", "channel_video_count")
                # a snapshot with no numbers (a v1 record without subscriberCount) would be the
                # nearest match for some videos and blank their channel stats
                if rec.get("fetched_at") and any(rec.get(c) is not None for c in stats):
                    self.conn.execute(
                        "INSERT OR REPLACE INTO channel_stats VALUES (?,?,?,?,?)",
                        (
                            rec["channel_id"],
                            _utc_iso(rec["fetched_at"]),
                            rec.get("subscribers"),
                            rec.get("channel_views"),
                            rec.get("channel_video_count"),
                        ),
                    )
                n += 1
        return n

    # ------------------------------------------------------------------ reads
    def video_ids(self) -> list[str]:
        return [r[0] for r in self.conn.execute("SELECT video_id FROM videos")]

    def video_ids_stalest_first(self) -> list[str]:
        """Video ids, those refreshed longest ago first (never refreshed: first of all), so a
        refresh cut short by quota carries on where the last one stopped."""
        # a video the API no longer returns counts as refreshed when it was last asked for:
        # otherwise it never gets a newer snapshot and every run spends its quota on it first
        rows = self.conn.execute(
            # an unreadable time ("NaT") would sort after every real one, as the freshest
            "SELECT v.video_id, MAX(COALESCE(MAX(CASE WHEN julianday(s.fetched_at) IS NOT NULL "
            "THEN s.fetched_at END), ''), COALESCE(c.checked_at, '')) "
            "AS last FROM videos v LEFT JOIN video_stats s USING (video_id) "
            "LEFT JOIN video_checks c USING (video_id) "
            "GROUP BY v.video_id ORDER BY last, v.video_id"
        )
        return [r[0] for r in rows]

    def mark_checked(self, video_ids: Iterable[str], checked_at: datetime | str) -> None:
        """Record that a refresh asked for these videos and got no snapshot back."""
        when = _utc_iso(checked_at)
        with self.conn:
            self.conn.executemany(
                "INSERT OR REPLACE INTO video_checks VALUES (?, ?)", [(v, when) for v in video_ids]
            )

    def thumbnail_urls(self) -> dict[str, str]:
        rows = self.conn.execute(
            "SELECT video_id, thumbnail_url FROM videos WHERE thumbnail_url IS NOT NULL"
        )
        return dict(rows.fetchall())

    def mark_uploads_collected(self, channel_id: str, collected_at: str) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO channel_uploads VALUES (?, ?)", (channel_id, collected_at)
            )

    def uploads_collected_at(self) -> dict[str, str]:
        return dict(self.conn.execute("SELECT channel_id, collected_at FROM channel_uploads"))

    def add_plan(self, plan: dict) -> int:
        """Store a plan (keys as the ``plans`` table, without plan_id); returns its id."""
        cols = [
            "created_at", "channel_id", "draft_title", "video_json", "trajectory_json", "age_days",
            "predicted_low", "predicted_median", "predicted_high", "model", "video_id",
        ]  # fmt: skip
        with self.conn:
            cur = self.conn.execute(
                f"INSERT INTO plans ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                [plan.get(c) for c in cols],
            )
        return int(cur.lastrowid)

    def plans(self) -> pd.DataFrame:
        return pd.read_sql_query("SELECT * FROM plans ORDER BY plan_id", self.conn)

    def link_plan(self, plan_id: int, video_id: str | None) -> None:
        """Link a plan to a stored video (None unlinks). The video must be stored and not
        already linked to another plan, or the review would count it twice."""
        if video_id is not None:
            if not self.conn.execute(
                "SELECT 1 FROM videos WHERE video_id = ?", (video_id,)
            ).fetchone():
                raise ValueError(f"video {video_id} is not in the database; collect it first")
            other = self.conn.execute(
                "SELECT plan_id FROM plans WHERE video_id = ? AND plan_id != ?", (video_id, plan_id)
            ).fetchone()
            if other:
                raise ValueError(f"video {video_id} is already linked to plan {other[0]}")
        with self.conn:
            cur = self.conn.execute(
                "UPDATE plans SET video_id = ? WHERE plan_id = ?", (video_id, plan_id)
            )
        if cur.rowcount == 0:
            raise KeyError(f"no plan {plan_id}")

    def channel_ids(self) -> list[str]:
        return [r[0] for r in self.conn.execute("SELECT channel_id FROM channels")]

    def video_ids_without_short_flag(self) -> list[str]:
        return [
            r[0] for r in self.conn.execute("SELECT video_id FROM videos WHERE is_short IS NULL")
        ]

    def set_short_flags(self, flags: dict[str, bool | None]) -> int:
        rows = [(None if v is None else int(v), k) for k, v in flags.items()]
        with self.conn:
            self.conn.executemany("UPDATE videos SET is_short = ? WHERE video_id = ?", rows)
        return len(rows)

    def known_channel_ids_without_stats(self) -> list[str]:
        rows = self.conn.execute(
            "SELECT DISTINCT v.channel_id FROM videos v "
            "LEFT JOIN channels c ON c.channel_id = v.channel_id WHERE c.channel_id IS NULL"
        )
        return [r[0] for r in rows if r[0]]

    def counts(self) -> dict[str, int]:
        q = {
            "videos": "SELECT COUNT(*) FROM videos",
            "snapshots": "SELECT COUNT(*) FROM video_stats",
            "channels": "SELECT COUNT(*) FROM channels",
        }
        return {k: self.conn.execute(v).fetchone()[0] for k, v in q.items()}

    def load_dataset(self, all_snapshots: bool = False) -> pd.DataFrame:
        """Return one row per video (latest snapshot) or one row per snapshot.

        Channel statistics come from the channel snapshot nearest in time to each video
        snapshot (``channel_fetched_at`` says which), so an old snapshot of a video is paired
        with the channel as it was then, not with its size today. ``subscribers`` is then
        estimated at the video's publish time from the channel's growth (see
        :func:`subscribers_at_publish`); ``subscribers_at_fetch`` keeps the matched count.
        """
        snapshot_filter = (
            ""
            if all_snapshots
            # an unreadable time ("NaT", left by old versions) sorts after every real one
            else "WHERE s.fetched_at = (SELECT MAX(fetched_at) FROM video_stats "
            "WHERE video_id = s.video_id AND julianday(fetched_at) IS NOT NULL)"
        )
        sql = f"""
            SELECT v.*, s.fetched_at, s.views, s.likes, s.comments,
                   c.subscribers, c.channel_views, c.channel_video_count, c.country
            FROM video_stats s
            JOIN videos v ON v.video_id = s.video_id
            LEFT JOIN channels c ON c.channel_id = v.channel_id
            {snapshot_filter}
        """
        df = normalise_frame(pd.read_sql_query(sql, self.conn))
        return self._channel_stats_as_of(df)

    def _channel_stats_as_of(self, df: pd.DataFrame) -> pd.DataFrame:
        snaps = pd.read_sql_query("SELECT * FROM channel_stats", self.conn)
        df["channel_fetched_at"] = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, UTC]")
        df["subscribers_at_fetch"] = df["subscribers"]
        if snaps.empty or df.empty:
            return df
        snaps["channel_fetched_at"] = pd.to_datetime(
            snaps.pop("fetched_at"), utc=True, errors="coerce", format="ISO8601"
        ).astype("datetime64[ns, UTC]")
        snaps = snaps.dropna(subset=["channel_fetched_at"]).sort_values("channel_fetched_at")
        cols = ["subscribers", "channel_views", "channel_video_count"]
        for c in cols:
            snaps[c] = pd.to_numeric(snaps[c], errors="coerce").astype(float)
        snaps = snaps.dropna(subset=cols, how="all")  # blank snapshots stored by older versions
        left = df[["channel_id", "fetched_at"]].copy()
        left["fetched_at"] = left["fetched_at"].astype("datetime64[ns, UTC]")
        left["_row"] = np.arange(len(df))

        # The channel snapshot nearest in time. If it is later than the video snapshot, its
        # total includes views the video had not reached yet; add_channel_history subtracts the
        # video's own views from the same time, so they don't leak into the channel average.
        matched = pd.merge_asof(
            left.sort_values("fetched_at"), snaps, left_on="fetched_at",
            right_on="channel_fetched_at", by="channel_id", direction="nearest",
        ).set_index("_row").sort_index()  # fmt: skip
        # A snapshot from before the video was published doesn't count it in its totals: take
        # the channel's first one after publishing instead, when there is one (a trending
        # video from a channel last refreshed months ago has none, and features.py allows for
        # a pre-publish total).
        published = df["published_at"].astype("datetime64[ns, UTC]").to_numpy()
        early = (matched["channel_fetched_at"].to_numpy() < published) & matched[
            "channel_fetched_at"
        ].notna().to_numpy()
        if early.any():
            q = pd.DataFrame({"channel_id": df["channel_id"].to_numpy()[early],
                              "published_at": published[early],
                              "_row": np.flatnonzero(early)})  # fmt: skip
            q = q.dropna(subset=["published_at"]).sort_values("published_at")
            after = pd.merge_asof(
                q, snaps, left_on="published_at", right_on="channel_fetched_at",
                by="channel_id", direction="forward",
            ).set_index("_row")  # fmt: skip
            after = after[after["channel_fetched_at"].notna()]
            matched.loc[after.index, cols + ["channel_fetched_at"]] = after[
                cols + ["channel_fetched_at"]
            ].to_numpy()
        found = matched["channel_fetched_at"].notna().to_numpy()
        # Channels with no snapshot keep the channels-table values. A snapshot's blank column
        # (v1 imports record only subscribers) stays blank rather than borrowing the table's
        # latest total: add_channel_history subtracts the video's views as of the snapshot's
        # time, so a later total would count the video's own later views as "other videos".
        for c in cols:
            df.loc[found, c] = matched.loc[found, c].to_numpy()
        df.loc[found, "channel_fetched_at"] = matched.loc[found, "channel_fetched_at"].to_numpy()
        df["subscribers_at_fetch"] = df["subscribers"]
        df["subscribers"] = subscribers_at_publish(df, snaps)
        return df

    # ------------------------------------------------------------------ v1 compatibility
    def import_legacy_json(self, path: str | Path, fetched_at: str | None = None) -> int:
        """Import a JSON cache written by the v1 ``projectFinal.py`` data collectors.

        v1 did not record when statistics were fetched; by default the file's modification time
        is used as the best available estimate.
        """
        path = Path(path)
        if fetched_at is None:
            fetched_at = (
                datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
                .replace(microsecond=0)
                .isoformat()
            )
        records = json.loads(path.read_text(encoding="utf-8"))
        videos, channels = [], {}
        for r in records:
            videos.append(
                {
                    "video_id": r["videoId"],
                    "channel_id": r.get("channelId"),
                    "channel_title": r.get("channelTitle", ""),
                    "title": r.get("title", ""),
                    "description": r.get("description", ""),
                    "tags": "",
                    "category_id": str(r.get("categoryId", "")),
                    "published_at": r.get("publishedAt"),
                    "views": r.get("views"),
                    "fetched_at": fetched_at,
                }
            )
            if r.get("channelId"):
                channels[r["channelId"]] = {
                    "channel_id": r["channelId"],
                    "channel_title": r.get("channelTitle", ""),
                    "subscribers": r.get("subscriberCount") or None,
                    "fetched_at": fetched_at,
                }
        # Never overwrite richer channel rows that were collected with the v2 client (they have
        # an uploads playlist); a row from an earlier legacy import is replaced by a newer one.
        current = {
            cid: (playlist, fetched)
            for cid, playlist, fetched in self.conn.execute(
                "SELECT channel_id, uploads_playlist, fetched_at FROM channels"
            )
        }
        replace = []
        for cid, c in channels.items():
            playlist, fetched = current.get(cid, (None, None))
            try:
                older = not fetched or _utc_iso(fetched) < _utc_iso(fetched_at)
            except ValueError:  # an unreadable stored time ("NaT"): anything is newer
                older = True
            if cid not in current or (not playlist and older and c["subscribers"] is not None):
                replace.append(c)
        self.upsert_channels(replace)
        # Every file's subscriber count is a snapshot worth keeping (growth estimates need
        # more than one), whatever the channels table holds; never over an existing one.
        with self.conn:
            self.conn.executemany(
                "INSERT OR IGNORE INTO channel_stats (channel_id, fetched_at, subscribers) "
                "VALUES (?,?,?)",
                [
                    (cid, _utc_iso(fetched_at), c["subscribers"])
                    for cid, c in channels.items()
                    if c["subscribers"] is not None
                ],  # fmt: skip
            )
        # View counts only grow: a legacy snapshot with fewer views than one fetched before its
        # date is misdated (the file's time is a copy's or checkout's, not the fetch's) and would
        # become the video's "latest" count. Leave those out.
        when = _utc_iso(fetched_at)
        earlier = dict(self.conn.execute(
            "SELECT video_id, MAX(views) FROM video_stats WHERE fetched_at <= ? GROUP BY video_id",
            (when,),
        ).fetchall())  # fmt: skip
        # ...and one with more views than a snapshot fetched after it, the other way round
        later = dict(self.conn.execute(
            "SELECT video_id, MIN(views) FROM video_stats WHERE fetched_at >= ? GROUP BY video_id",
            (when,),
        ).fetchall())  # fmt: skip
        videos = [
            v for v in videos
            if v["views"] is None or (
                (earlier.get(v["video_id"]) is None
                 or float(v["views"]) >= float(earlier[v["video_id"]]))
                and (later.get(v["video_id"]) is None
                     or float(v["views"]) <= float(later[v["video_id"]])))
        ]  # fmt: skip
        return self.upsert_videos(videos, source=f"legacy:{path.name}", keep_existing=True)


# Estimating a channel's size when an older video went up, from its snapshots' growth.
MIN_GROWTH_SPAN_DAYS = 14  # snapshots closer together than this say too little about growth
MAX_GROWTH_PER_DAY = np.log(2) / 30  # at most doubling (or halving) per month
MAX_EXTRAPOLATION_DAYS = 365  # beyond this before/after the snapshots, hold the estimate
MAX_EXTRAPOLATED_FACTOR = 10.0  # and never move more than 10x from the nearest snapshot


def subscribers_at_publish(df: pd.DataFrame, snaps: pd.DataFrame) -> pd.Series:
    """Each row's subscriber count at its video's publish time.

    A prediction is made before publishing, with the channel's size then, so training rows
    should use the size at publish time too, not at the (later) fetch. Between two channel
    snapshots this interpolates log subscribers; before the first or after the last it
    extrapolates the channel's average growth rate, bounded (see the constants above).
    Channels with a single snapshot, or snapshots too close together, keep ``subscribers``.
    """
    out = df["subscribers"].astype(float).copy()
    snaps = snaps[snaps["subscribers"] > 0]
    day = np.timedelta64(1, "D")
    epoch = pd.Timestamp(0, tz="UTC")
    # each channel's rows, found once (a scan of the frame per channel was channels x rows)
    known = df["subscribers"].notna().to_numpy()
    positions = {c: p[known[p]] for c, p in df.groupby("channel_id", sort=False).indices.items()}
    for channel, group in snaps.groupby("channel_id"):
        t = ((group["channel_fetched_at"] - epoch) / day).to_numpy(float)
        y = np.log(group["subscribers"].to_numpy(float))
        span = t[-1] - t[0]
        if not channel or span < MIN_GROWTH_SPAN_DAYS:
            continue
        # a channel that has since hidden its count stays unknown (NaN, the model's missing
        # flag), not an estimate from its old visible snapshots
        rows = positions.get(channel, np.empty(0, dtype=int))
        if not len(rows):
            continue
        tp = ((df["published_at"].iloc[rows] - epoch) / day).to_numpy(float)
        rate = np.clip((y[-1] - y[0]) / span, -MAX_GROWTH_PER_DAY, MAX_GROWTH_PER_DAY)
        before = np.clip(tp - t[0], -MAX_EXTRAPOLATION_DAYS, 0)
        after = np.clip(tp - t[-1], 0, MAX_EXTRAPOLATION_DAYS)
        cap = np.log(MAX_EXTRAPOLATED_FACTOR)
        est = np.interp(tp, t, y)  # flat outside the snapshots ...
        # Between two snapshots, rise (or fall) from the last one before publishing at most as
        # fast as MAX_GROWTH_PER_DAY: a later snapshot includes the subscribers the video itself
        # brought in, and a viral upload would otherwise raise its own input.
        k = np.clip(np.searchsorted(t, tp, side="right") - 1, 0, len(t) - 1)
        within = (tp > t[0]) & (tp < t[-1])
        step = MAX_GROWTH_PER_DAY * np.maximum(tp - t[k], 0)
        est = np.where(within, np.clip(est, y[k] - step, y[k] + step), est)
        est = est + np.clip(rate * (before + after), -cap, cap)  # ... plus bounded growth
        out.iloc[rows] = np.exp(est).round()
    return out


def _utc_iso(value: Any) -> str:
    """A timestamp as UTC ISO text. Snapshots are picked by MAX(fetched_at) on the text, which
    only orders correctly when every value has the same offset (a user-typed
    ``import-legacy --fetched-at`` may not)."""
    ts = pd.Timestamp(value)
    if pd.isna(ts):  # stored as "NaT", which sorts after every real time as the latest
        raise ValueError(f"missing or unreadable timestamp: {value!r}")
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return ts.isoformat()


def normalise_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce dtypes so that downstream code can rely on them."""
    df = df.copy()
    for col in ("published_at", "fetched_at"):
        df[col] = pd.to_datetime(df[col], utc=True, errors="coerce", format="ISO8601")
    for col in (
        "title", "description", "tags", "channel_title", "category_id", "channel_id",
        "default_language",
    ):  # fmt: skip
        if col not in df:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)
    for col in (
        "views",
        "subscribers",
        "channel_views",
        "channel_video_count",
        "duration_s",
        "caption",
        "is_short",
        "likes",
        "comments",
    ):
        if col not in df:
            df[col] = float("nan")
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    if "definition" not in df:
        df["definition"] = None
    df = df.dropna(subset=["views", "published_at", "fetched_at"])
    return df.reset_index(drop=True)
