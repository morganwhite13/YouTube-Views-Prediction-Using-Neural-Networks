"""Round 141: the YouTube API client. The API key is removed from errors before they are
logged or printed; a page that repeats its token ends the paging instead of spending the
budget; a request that never left the machine costs no quota and an offline run says so;
the server's Retry-After is waited out; a lasting rate limit stops collection instead of
skipping every channel as deleted."""

import socket

import pytest

import ytviews.youtube as yt
from ytviews.youtube import QuotaExceeded, YouTubeClient


class _Once:
    def __init__(self, exc, times=1):
        self.exc, self.left, self.calls = exc, times, 0

    def execute(self):
        self.calls += 1
        if self.left:
            self.left -= 1
            raise self.exc
        return {"ok": True}


def _http_error(status, reason, headers=None):
    class R(dict):
        pass

    resp = R(headers or {})
    resp.status = status
    url = "https://youtube.googleapis.com/youtube/v3/videos?id=x&key=AIzaSECRET123&alt=json"
    exc = Exception(f"<HttpError {status} when requesting {url}>")
    exc.uri = url
    exc.resp = resp
    exc.content = f'{{"error": {{"errors": [{{"reason": "{reason}"}}]}}}}'.encode()
    return exc


def test_the_api_key_never_reaches_a_message(monkeypatch):
    monkeypatch.setattr(yt.time, "sleep", lambda s: None)
    client = YouTubeClient(service=object())
    with pytest.raises(Exception) as info:
        client._execute(_Once(_http_error(404, "playlistNotFound")), 1)
    assert "AIzaSECRET123" not in str(info.value) + repr(info.value) + info.value.uri


def test_a_repeated_page_token_ends_the_paging():
    calls = []

    class Items:
        def list(self, **kw):
            calls.append(kw)
            return type("Req", (), {"execute": lambda self: {"items": [], "nextPageToken": "T"}})()

    service = type("S", (), {"playlistItems": lambda self: Items()})()
    client = YouTubeClient(service=service, quota_budget=1000)
    assert client.upload_ids("UUx", max_videos=200) == []
    assert len(calls) <= 2 and client.quota_used <= 2  # was the whole budget


def test_an_offline_request_costs_nothing_and_says_offline(monkeypatch):
    monkeypatch.setattr(yt.time, "sleep", lambda s: None)
    client = YouTubeClient(service=object(), quota_budget=150)
    with pytest.raises(socket.gaierror):  # was QuotaExceeded: "raise --quota-budget"
        client._execute(_Once(socket.gaierror("no DNS"), times=10), 100)
    assert client.quota_used == 0  # was 100 per attempt


def test_retry_after_is_waited_out(monkeypatch):
    waits = []
    monkeypatch.setattr(yt.time, "sleep", waits.append)
    client = YouTubeClient(service=object())
    client._execute(_Once(_http_error(429, "rateLimitExceeded", {"retry-after": "30"})), 1)
    assert waits and waits[0] >= 30  # was 1 s: the back-off gave up inside the limit's window


def test_a_lasting_rate_limit_stops_collection(monkeypatch, tmp_path):
    from ytviews.collect import collect_channels
    from ytviews.store import VideoStore

    monkeypatch.setattr(yt.time, "sleep", lambda s: None)

    class Client:
        quota_used = 0

        def channels(self, ids):
            return [{"channel_id": c, "channel_title": c, "uploads_playlist": f"UU{c}",
                     "fetched_at": "2026-12-01T00:00:00+00:00"} for c in ids]  # fmt: skip

        def upload_ids(self, playlist, n):
            raise _http_error(403, "userRateLimitExceeded")

    with VideoStore(tmp_path / "db.sqlite") as store, pytest.raises(Exception) as info:
        collect_channels(Client(), store, ["UCa", "UCb", "UCc"])
    assert not isinstance(info.value, QuotaExceeded)  # raised, not three channels skipped
