"""Round 96: collection reports a refused key, keeps paid-for search pages, and tells
"offline" from "a server that answers with errors" at any point in a run."""

import io
import urllib.error
import urllib.request

import pytest

from ytviews import benchmark, collect
from ytviews.collect import _OfflineBreaker, collect_search, collect_trending, download_thumbnails
from ytviews.store import VideoStore
from ytviews.youtube import QuotaExceeded, YouTubeClient


class _HttpError(Exception):
    def __init__(self, status):
        super().__init__(f"HTTP {status}")
        self.resp = type("R", (), {"status": status})()


class _Refused:
    """Every trending chart refused, as with an invalid API key (a 400)."""

    def trending(self, **kw):
        raise _HttpError(400)


def test_an_invalid_key_is_reported_not_stored_as_zero_videos(tmp_path):
    with VideoStore(tmp_path / "d.db") as store, pytest.raises(_HttpError):  # was: 0 stored
        collect_trending(_Refused(), store, regions=("US", "GB"), category_ids=(None, "20"))


def test_a_pair_without_a_chart_is_still_skipped(tmp_path):
    class OneMissing:
        def trending(self, region, category_id, max_videos):
            if category_id == "20":
                raise _HttpError(404)
            return []

    with VideoStore(tmp_path / "d.db") as store:
        assert collect_trending(OneMissing(), store, category_ids=(None, "20")) == 0


class _Search:
    def list(self, **kw):
        page = int(kw.get("pageToken") or 0)
        resp = {"items": [{"snippet": {"channelId": f"UC{page}-{i % 10}"}} for i in range(50)],
                "nextPageToken": str(page + 1)}  # fmt: skip
        return type("Req", (), {"execute": lambda self: resp})()


def test_running_out_of_quota_mid_search_keeps_the_pages_paid_for(tmp_path, monkeypatch):
    service = type("S", (), {"search": lambda self: _Search()})()
    client = YouTubeClient(service=service, quota_budget=150)  # one page (100), not two
    sampled = []

    def sample(client, store, ids, **kw):
        sampled.extend(ids)
        return len(ids)

    monkeypatch.setattr(collect, "collect_channels", sample)
    with VideoStore(tmp_path / "d.db") as store, pytest.raises(QuotaExceeded):
        collect_search(client, store, ["minecraft", "never searched"], channels_per_query=25)
    assert len(sampled) == 10  # page 1's channels, bought for 100 units; was none


def test_the_breaker_trips_on_a_connection_lost_part_way():
    b = _OfflineBreaker("x")
    b.ok()  # a success first: before, the breaker could never trip after one
    for _ in range(collect.OFFLINE_AFTER):
        b.network_error()
    assert b.tripped
    with pytest.raises(OSError, match="in a row"):
        b.check()


def test_scattered_errors_between_answers_dont_trip_it():
    b = _OfflineBreaker("x")
    for _ in range(3):  # one error short of the limit, then an answer, three times over
        for _ in range(collect.OFFLINE_AFTER - 1):
            b.network_error()
        b.ok()
    assert not b.tripped


def test_a_thumbnail_server_answering_404s_is_not_offline(tmp_path, monkeypatch, fake_youtube):
    from ytviews.collect import collect_channels

    n = [0]

    def flaky(url, timeout):
        n[0] += 1
        if n[0] % 2:  # every other request times out; the rest are 404s (removed videos)
            raise urllib.error.URLError("timed out")
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, io.BytesIO())

    with VideoStore(tmp_path / "d.db") as store:
        collect_channels(YouTubeClient(service=fake_youtube), store, ["UC1"],
                         max_videos_per_channel=20)  # fmt: skip
        with store.conn:
            store.conn.execute(
                "UPDATE videos SET thumbnail_url = 'https://img.example/' || video_id"
            )
        monkeypatch.setattr(urllib.request, "urlopen", flaky)
        ok, failed = download_thumbnails(store, tmp_path / "t", workers=1)  # was: OSError
    assert ok == 0 and failed == n[0] > collect.OFFLINE_AFTER


def test_the_benchmark_downloads_thumbnails_when_youtube_com_is_blocked(tmp_path, monkeypatch):
    def blocked(store):
        raise OSError("youtube.com unreachable")

    got = []
    monkeypatch.setattr(collect, "detect_shorts", blocked)
    monkeypatch.setattr(
        collect, "download_thumbnails", lambda store, folder: got.append(1) or (3, 0)
    )
    lines = []
    benchmark.enrich(object(), tmp_path / "d.db", log=lines.append)
    assert got == [1] and "Thumbnails: 3 new, 0 failed" in lines  # was skipped with the Shorts
