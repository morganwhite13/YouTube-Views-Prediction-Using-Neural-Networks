import pytest

from ytviews.collect import collect_channels, keep_video
from ytviews.store import VideoStore
from ytviews.youtube import QuotaExceeded, YouTubeClient, parse_duration, parse_video


@pytest.mark.parametrize(
    "value, seconds",
    [("PT4M13S", 253), ("PT1H", 3600), ("P1DT2H", 93600), ("PT45S", 45), ("P0D", 0)],
)
def test_parse_duration(value, seconds):
    assert parse_duration(value) == seconds


def test_parse_duration_invalid():
    assert parse_duration(None) is None
    assert parse_duration("garbage") is None


def test_parse_video_flattens_record(fake_youtube):
    rec = parse_video(fake_youtube.video_item("v005"), "2024-02-01T00:00:00+00:00")
    assert rec["video_id"] == "v005"
    assert rec["views"] == 1005
    assert rec["tags"] == "a|b"
    assert rec["duration_s"] == 253
    assert rec["comments"] is None


def test_videos_are_batched_50_per_call(fake_youtube):
    client = YouTubeClient(service=fake_youtube)
    out = client.videos(fake_youtube.uploads)  # 120 ids
    assert len(out) == 120
    assert len(fake_youtube._videos.calls) == 3
    assert client.quota_used == 3


def test_upload_ids_paginates(fake_youtube):
    client = YouTubeClient(service=fake_youtube)
    ids = client.upload_ids("UU1", max_videos=75)
    assert ids == fake_youtube.uploads[:75]
    assert len(fake_youtube._playlist.calls) == 2


def test_quota_budget_is_enforced(fake_youtube):
    client = YouTubeClient(service=fake_youtube, quota_budget=150)
    client.search_channel_ids("x")
    with pytest.raises(QuotaExceeded):
        client.search_channel_ids("y")


def test_keep_video_filters():
    assert keep_video({"views": 10, "default_language": "en-GB"})
    assert not keep_video({"views": 10, "default_language": "fr"})
    assert keep_video({"views": 10, "default_language": "fr"}, language=None)
    assert not keep_video({"views": None})
    assert not keep_video({"views": 10, "live_broadcast": "upcoming"})


def test_collect_channels_stores_videos(fake_youtube, tmp_path):
    client = YouTubeClient(service=fake_youtube)
    with VideoStore(tmp_path / "db.sqlite") as store:
        n = collect_channels(client, store, ["UC1"], max_videos_per_channel=20)
        assert n == 19  # v007 is French and filtered out
        df = store.load_dataset()
    assert len(df) == 19
    assert df["subscribers"].eq(1000).all()
    # 1 channels call + 1 playlist page + 1 videos batch
    assert client.quota_used == 3


class _Search:
    """Search results where each page of 50 videos covers 10 channels."""

    def __init__(self, pages=10):
        self.calls, self.pages = [], pages

    def list(self, **kw):
        self.calls.append(kw)
        page = int(kw.get("pageToken") or 0)
        items = [{"snippet": {"channelId": f"UC{page}-{i % 10}"}} for i in range(50)]
        resp = {"items": items}
        if page + 1 < self.pages:
            resp["nextPageToken"] = str(page + 1)
        return type("Req", (), {"execute": lambda self: resp})()


def _search_client(search):
    service = type("S", (), {"search": lambda self: search})()
    return YouTubeClient(service=service)


def test_search_reads_more_pages_until_it_has_enough_channels():
    search = _Search()
    client = _search_client(search)
    ids = client.search_channel_ids("minecraft", max_results=25)
    assert len(ids) == 25 and len(set(ids)) == 25
    assert len(search.calls) == 3 and client.quota_used == 300  # 10 new channels per page


def test_search_stops_at_its_page_cap_and_when_results_run_out():
    from ytviews.youtube import SEARCH_MAX_PAGES

    search = _Search()
    assert len(_search_client(search).search_channel_ids("x", max_results=500)) == 10 * 3
    assert len(search.calls) == SEARCH_MAX_PAGES
    short = _Search(pages=1)
    assert len(_search_client(short).search_channel_ids("x", max_results=25)) == 10
    assert len(short.calls) == 1


class _Failing:
    def __init__(self, exc, fail_times):
        self.exc, self.left, self.calls = exc, fail_times, 0

    def execute(self):
        self.calls += 1
        if self.left:
            self.left -= 1
            raise self.exc
        return {"ok": True}


def _http_error(status, reason):
    exc = Exception(f"HTTP {status}")
    exc.resp = type("R", (), {"status": status})()
    exc.content = f'{{"error": {{"errors": [{{"reason": "{reason}"}}]}}}}'.encode()
    return exc


@pytest.mark.parametrize(
    ("exc", "retried"),
    [
        (ConnectionResetError("reset"), True),
        (TimeoutError("timed out"), True),
        (_http_error(503, "backendError"), True),
        (_http_error(403, "userRateLimitExceeded"), True),
        (_http_error(403, "forbidden"), False),
        (type("TransportError", (Exception,), {"__module__": "google.auth.exceptions"})(), True),
        (TypeError("bad argument"), False),  # a bug: raised at once, no back-off
        (KeyError("items"), False),
        (type("RefreshError", (Exception,), {"__module__": "google.auth.exceptions"})(), False),
    ],
)
def test_only_errors_that_can_pass_are_retried(monkeypatch, exc, retried):
    import ytviews.youtube

    monkeypatch.setattr(ytviews.youtube.time, "sleep", lambda s: None)
    client = YouTubeClient(service=object())
    request = _Failing(exc, fail_times=1)
    if retried:
        assert client._execute(request, 1) == {"ok": True} and request.calls == 2
    else:
        with pytest.raises(type(exc)):
            client._execute(request, 1)
        assert request.calls == 1


def test_search_stops_when_a_page_finds_no_new_channel():
    class Same(_Search):
        def list(self, **kw):
            req = super().list(**kw)
            resp = req.execute()
            resp["items"] = [{"snippet": {"channelId": "UC-only"}}] * 50  # one channel's videos
            return type("Req", (), {"execute": lambda self: resp})()

    search = Same()
    assert _search_client(search).search_channel_ids("x", max_results=25) == ["UC-only"]
    assert len(search.calls) == 2  # the second page added nothing: stop paying for more
