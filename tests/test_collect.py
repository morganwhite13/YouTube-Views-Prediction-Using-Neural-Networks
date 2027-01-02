"""Collection paths the other tests don't reach: refresh, search, broken channels, thumbnails."""

import urllib.request

import pytest

from ytviews import collect
from ytviews.collect import (
    collect_channels,
    collect_search,
    download_thumbnails,
    recently_fetched,
    refresh,
)
from ytviews.store import VideoStore
from ytviews.youtube import QuotaExceeded, YouTubeClient


def test_refresh_adds_a_snapshot_per_video_and_updates_channels(
    fake_youtube, tmp_path, monkeypatch
):
    from ytviews import youtube

    with VideoStore(tmp_path / "d.db") as store:
        client = YouTubeClient(service=fake_youtube)
        assert collect_channels(client, store, ["UC1"], max_videos_per_channel=60) > 0
        before = store.counts()
        # a day later (snapshots are keyed by video and fetch time, to the second)
        monkeypatch.setattr(youtube, "utcnow_iso", lambda: "2099-01-01T00:00:00+00:00")
        assert refresh(client, store) == before["videos"]
        after = store.counts()
    assert after["videos"] == before["videos"]
    assert after["snapshots"] == 2 * before["snapshots"]  # one new snapshot per video
    assert after["channels"] == before["channels"]


def test_search_discovers_channels_and_collects_their_uploads(fake_youtube, tmp_path):
    with VideoStore(tmp_path / "d.db") as store:
        client = YouTubeClient(service=fake_youtube)
        n = collect_search(client, store, ["minecraft"], max_videos_per_channel=10)
        assert n > 0 and store.counts()["channels"] == 1  # the same channel found 3 times


def test_a_broken_channel_is_skipped_but_running_out_of_quota_stops(fake_youtube, tmp_path):
    def upload_ids(playlist, n):
        if playlist == "UUbad":
            exc = RuntimeError("playlist not found")  # deleted or private uploads: an API 404
            exc.resp = type("R", (), {"status": 404})()
            raise exc
        return ["v001", "v002"]

    with VideoStore(tmp_path / "d.db") as store:
        client = YouTubeClient(service=fake_youtube)
        client.upload_ids = upload_ids
        assert collect_channels(client, store, ["bad", "good"]) == 2
        assert set(store.uploads_collected_at()) == {"good"}

        def out_of_quota(playlist, n):
            raise QuotaExceeded("quota used up")

        client.upload_ids = out_of_quota
        with pytest.raises(QuotaExceeded):
            collect_channels(client, store, ["good"])


def test_recently_fetched_skips_unreadable_timestamps(tmp_path):
    with VideoStore(tmp_path / "d.db") as store:
        store.mark_uploads_collected("fresh", collect.utcnow_iso())
        store.mark_uploads_collected("naive", collect.utcnow_iso().replace("Z", ""))
        store.mark_uploads_collected("old", "2000-01-01T00:00:00Z")
        store.mark_uploads_collected("junk", "not a date")
        assert recently_fetched(store, days=1) == {"fresh", "naive"}


class _Response:
    def __init__(self, data: bytes):
        self.data = data

    def read(self) -> bytes:
        return self.data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_download_thumbnails_saves_good_ones_and_counts_failures(
    fake_youtube, tmp_path, monkeypatch
):
    with VideoStore(tmp_path / "d.db") as store:
        collect_channels(YouTubeClient(service=fake_youtube), store, ["UC1"],
                         max_videos_per_channel=3)  # fmt: skip
        ids = sorted(store.video_ids())
        with store.conn:
            for vid in ids:
                store.conn.execute("UPDATE videos SET thumbnail_url = ? WHERE video_id = ?",
                                   (f"https://img.example/{vid}.jpg", vid))  # fmt: skip
        bad = ids[0]

        import io

        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (8, 8)).save(buf, "JPEG")  # a real image: other bodies aren't saved

        def urlopen(url, timeout):
            if bad in url:
                raise OSError("404")
            return _Response(buf.getvalue())

        monkeypatch.setattr(urllib.request, "urlopen", urlopen)
        folder = tmp_path / "thumbs"
        assert download_thumbnails(store, folder, workers=2) == (len(ids) - 1, 1)
        assert not (folder / f"{bad}.jpg").exists()
        assert not list(folder.glob("*.part"))  # nothing half-written left behind
        assert (folder / f"{ids[1]}.jpg").read_bytes() == buf.getvalue()
        # already downloaded files are skipped; only the failed one is tried again
        assert download_thumbnails(store, folder, workers=2) == (0, 1)
        assert download_thumbnails(store, folder, workers=2, overwrite=True) == (len(ids) - 1, 1)


def test_thumbnails_stop_and_raise_oserror_when_offline(tmp_path, monkeypatch, fake_youtube):
    import pytest

    from ytviews import collect

    calls = []

    def unreachable(url, timeout):
        calls.append(url)
        raise urllib.error.URLError("timed out")

    with VideoStore(tmp_path / "d.db") as store:
        collect_channels(YouTubeClient(service=fake_youtube), store, ["UC1"],
                         max_videos_per_channel=20)  # fmt: skip
        with store.conn:
            store.conn.execute(
                "UPDATE videos SET thumbnail_url = 'https://img.example/' || video_id"
            )
        monkeypatch.setattr(urllib.request, "urlopen", unreachable)
        with pytest.raises(OSError, match="unreachable"):
            download_thumbnails(store, tmp_path / "t", workers=1)
    assert len(calls) == collect.OFFLINE_AFTER  # not one timeout per stored video
