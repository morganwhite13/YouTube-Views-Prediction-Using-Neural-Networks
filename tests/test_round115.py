"""Round 115: durations in weeks, quota counted for timeouts, search pages kept on a server
error, corrupt images unreadable not fatal, failures not remembered, non-images not saved."""

import io

import pytest
from PIL import Image

from ytviews import images
from ytviews.collect import _is_image
from ytviews.youtube import YouTubeClient, parse_duration


def test_durations_over_a_week():
    assert parse_duration("P1W1DT2H") == 7 * 86400 + 86400 + 7200  # was None


def test_a_timed_out_request_counts_against_the_budget(monkeypatch):
    import time

    monkeypatch.setattr(time, "sleep", lambda s: None)

    class Req:
        def execute(self):
            raise TimeoutError("read timed out")

    client = YouTubeClient(service=object(), max_retries=1)
    with pytest.raises(OSError):
        client._execute(Req(), 100)
    assert client.quota_used == 200  # two attempts that may have reached YouTube; was 0


def test_search_pages_paid_for_survive_a_server_error():
    class Search:
        def __init__(self):
            self.n = 0

        def list(self, **kw):
            self.n += 1
            n = self.n

            def execute(_):
                if n > 1:
                    raise ValueError("server error that outlasted the retries")
                return {"items": [{"snippet": {"channelId": f"UC{i}"}} for i in range(5)],
                        "nextPageToken": "2"}  # fmt: skip

            return type("Req", (), {"execute": execute})()

    s = Search()
    client = YouTubeClient(service=type("S", (), {"search": lambda self: s})())
    with pytest.raises(ValueError) as info:
        client.search_channel_ids("x", max_results=50)
    assert info.value.channel_ids == [f"UC{i}" for i in range(5)]  # was lost


@pytest.mark.parametrize("error", [SyntaxError("broken PNG file"), EOFError()])
def test_a_decoder_error_is_unreadable_not_fatal(tmp_path, monkeypatch, error):
    path = tmp_path / "t.png"
    Image.new("RGB", (8, 8)).save(path)

    class Broken:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def convert(self, mode):
            raise error  # what some corrupt PNG chunks and truncated files raise in Pillow

        def __getattr__(self, name):  # load, getexif, mode...: since round 128 the decode
            raise error  # step reads more of the image than convert

    monkeypatch.setattr(Image, "open", lambda p: Broken())
    assert images._open(path) is None  # was raised, stopping a training run


def test_a_failed_read_is_not_remembered(tmp_path, monkeypatch):
    path = tmp_path / "t.jpg"
    Image.new("RGB", (8, 8)).save(path)
    real, calls = images._open, []

    def flaky(p, *args):  # round 128 passes the decode version
        calls.append(p)
        return None if len(calls) == 1 else real(p, *args)  # e.g. too many open files, once

    monkeypatch.setattr(images, "_open", flaky)
    images._STATS_MEMO.clear()
    assert images._cached_stats(path) is None
    assert images._cached_stats(path) is not None  # was None for the rest of the process


def test_only_images_are_saved_as_thumbnails():
    buf = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buf, "JPEG")
    assert _is_image(buf.getvalue())
    assert not _is_image(b"") and not _is_image(b"<html>captive portal</html>")
