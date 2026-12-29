"""Round 64: collection keeps what it paid for, counts failed calls, stops on outages."""

import pytest

from ytviews import collect
from ytviews.collect import collect_channels, collect_search, collect_trending
from ytviews.store import VideoStore
from ytviews.youtube import QuotaExceeded, YouTubeClient


def _http(status):
    exc = RuntimeError(f"HTTP {status}")
    exc.resp = type("R", (), {"status": status})()
    return exc


class _Request:
    def __init__(self, outcomes):
        self.outcomes = outcomes

    def execute(self):
        out = self.outcomes.pop(0)
        if isinstance(out, BaseException):
            raise out
        return out


def test_failed_attempts_count_against_the_quota(monkeypatch):
    monkeypatch.setattr("ytviews.youtube.time.sleep", lambda s: None)
    client = YouTubeClient(service=object(), quota_budget=1000)
    client._execute(_Request([_http(503), _http(503), {"items": []}]), 100)
    assert client.quota_used == 300


def test_a_network_outage_stops_collection_instead_of_skipping_every_channel(
    fake_youtube, tmp_path
):
    def offline(playlist, n):
        raise ConnectionError("network unreachable")

    with VideoStore(tmp_path / "d.db") as store:
        client = YouTubeClient(service=fake_youtube)
        client.upload_ids = offline
        with pytest.raises(ConnectionError):
            collect_channels(client, store, ["good"])


def test_one_bad_trending_region_is_skipped(fake_youtube, tmp_path):
    with VideoStore(tmp_path / "d.db") as store:
        client = YouTubeClient(service=fake_youtube)
        real = client.trending

        def trending(region, **kw):
            if region == "XX":
                raise _http(400)
            return real(region=region, **kw)

        client.trending = trending
        assert collect_trending(client, store, regions=["US", "XX"], expand_channels=False) > 0


def test_running_out_during_a_later_search_keeps_the_earlier_channels(monkeypatch, tmp_path):
    calls = []

    class Client:
        quota_used = 0

        def search_channel_ids(self, q, **kw):
            calls.append(kw.get("language"))
            if q == "travel":
                raise QuotaExceeded("budget")
            return ["c1", "c2"]

    sampled = []
    monkeypatch.setattr(collect, "collect_channels",
                        lambda client, store, ids, **kw: sampled.extend(ids) or 0)  # fmt: skip
    with pytest.raises(QuotaExceeded):
        collect_search(Client(), None, ["cooking", "travel"], language="de")
    assert sampled == ["c1", "c2"]
    assert calls == ["de", "de"]  # the search asks for the language that's kept
