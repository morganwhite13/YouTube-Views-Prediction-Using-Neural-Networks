from __future__ import annotations

import os

# Same CLI output everywhere: Typer forces a coloured terminal when GITHUB_ACTIONS is set, which
# puts ANSI codes inside wrapped messages on CI only. Set before anything imports Typer.
os.environ["NO_COLOR"] = "1"

from datetime import datetime, timezone  # noqa: E402

import pytest

from ytviews.images import attach_thumbnails, thumbnail_dir_for
from ytviews.pipeline import run_experiment
from ytviews.store import VideoStore
from ytviews.synthetic import write_synthetic_db
from ytviews.train import TrainConfig

_NETWORK_ATTEMPTS: list = []


@pytest.fixture(autouse=True, scope="session")
def _no_network():
    """Tests stay offline (CONTRIBUTING.md): connections beyond this machine are refused and
    recorded, and the test that made one fails (see _offline_check), even if the code under
    test swallowed the error. Proxy variables are cleared so a proxy can't hide the host."""
    import socket

    real_connect = socket.socket.connect

    def guarded(self, address):
        host = address[0] if isinstance(address, tuple) else address
        local = not isinstance(host, str) or host in ("localhost", "127.0.0.1", "::1", "")
        if not local and not host.startswith(("/", "\0")):
            _NETWORK_ATTEMPTS.append(address)
            raise OSError(f"tests must not use the network (tried {address!r})")
        return real_connect(self, address)

    real_getaddrinfo = socket.getaddrinfo

    def guarded_lookup(host, *args, **kwargs):
        if isinstance(host, str) and host not in ("localhost", "127.0.0.1", "::1", ""):
            _NETWORK_ATTEMPTS.append(host)
            raise socket.gaierror(f"tests must not use the network (looked up {host!r})")
        return real_getaddrinfo(host, *args, **kwargs)

    mp = pytest.MonkeyPatch()
    mp.setattr(socket, "getaddrinfo", guarded_lookup)
    for var in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "https_proxy", "http_proxy",
                "all_proxy"):  # fmt: skip
        mp.delenv(var, raising=False)
    mp.setattr(socket.socket, "connect", guarded)
    yield
    mp.undo()


@pytest.fixture(autouse=True)
def _offline_check():
    before = len(_NETWORK_ATTEMPTS)
    yield
    tried = _NETWORK_ATTEMPTS[before:]
    if tried:
        pytest.fail(f"this test tried to use the network: {sorted(set(map(str, tried)))[:3]}")


@pytest.fixture(autouse=True, scope="session")
def _isolated_cache(tmp_path_factory):
    """Keep the embedding cache out of the user's ~/.cache during tests."""
    mp = pytest.MonkeyPatch()
    mp.setenv("YTVIEWS_CACHE_DIR", str(tmp_path_factory.mktemp("cache")))
    yield
    mp.undo()


@pytest.fixture(scope="session")
def synthetic_db(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "synthetic.db"
    # A fixed "now": the data (and so the small model trained on it) would otherwise change with
    # the clock, and the learned-effect tests would pass or fail with the time of day.
    write_synthetic_db(path, n_channels=40, seed=1, now=datetime(2026, 6, 1, tzinfo=timezone.utc))
    return path


@pytest.fixture(scope="session")
def synthetic_df(synthetic_db):
    with VideoStore(synthetic_db) as store:
        return store.load_dataset(all_snapshots=True)


@pytest.fixture(scope="session")
def trained(synthetic_db, synthetic_df, tmp_path_factory):
    """A small model trained on synthetic data: (model_dir, meta)."""
    out = tmp_path_factory.mktemp("model")
    cfg = TrainConfig(ensemble=2, epochs=60, patience=10)
    df = attach_thumbnails(synthetic_df, thumbnail_dir_for(synthetic_db))
    meta = run_experiment(
        df, out, text_encoder="tfidf", image_encoder="stats", config=cfg, log=lambda _: None
    )
    return out, meta


class _Request:
    def __init__(self, response):
        self._response = response

    def execute(self):
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


class FakeResource:
    def __init__(self, handler):
        self._handler = handler
        self.calls: list[dict] = []

    def list(self, **kwargs):
        self.calls.append(kwargs)
        return _Request(self._handler(**kwargs))


class FakeYouTube:
    """Stands in for googleapiclient's service object."""

    def __init__(self, n_uploads: int = 120):
        self.uploads = [f"v{i:03d}" for i in range(n_uploads)]
        self._videos = FakeResource(self._video_list)
        self._channels = FakeResource(self._channel_list)
        self._playlist = FakeResource(self._playlist_items)
        self._search = FakeResource(lambda **kw: {"items": [{"snippet": {"channelId": "UC1"}}] * 3})

    def videos(self):
        return self._videos

    def channels(self):
        return self._channels

    def playlistItems(self):  # noqa: N802 - mirrors the Google API name
        return self._playlist

    def search(self):
        return self._search

    @staticmethod
    def video_item(vid: str) -> dict:
        n = int(vid[1:]) if vid[1:].isdigit() else 0
        return {
            "id": vid,
            "snippet": {
                "channelId": "UC1",
                "channelTitle": "Chan",
                "title": f"Video {vid}",
                "description": "desc",
                "tags": ["a", "b"],
                "categoryId": "20",
                "publishedAt": "2024-01-01T12:00:00Z",
                "liveBroadcastContent": "none",
                "defaultAudioLanguage": "fr" if n == 7 else "en-US",
            },
            "statistics": {"viewCount": str(1000 + n), "likeCount": "5"},
            "contentDetails": {"duration": "PT4M13S", "definition": "hd", "caption": "false"},
        }

    def _video_list(self, id=None, chart=None, **kw):
        if chart:
            return {"items": [self.video_item("v001"), self.video_item("v002")]}
        return {"items": [self.video_item(v) for v in id.split(",")]}

    def _channel_list(self, id, **kw):
        return {
            "items": [
                {
                    "id": cid,
                    "snippet": {"title": f"Channel {cid}"},
                    "statistics": {
                        "subscriberCount": "1000",
                        "viewCount": "50000",
                        "videoCount": "120",
                    },
                    "contentDetails": {"relatedPlaylists": {"uploads": f"UU{cid}"}},
                }
                for cid in id.split(",")
            ]
        }

    def _playlist_items(self, playlistId, maxResults, pageToken=None, **kw):
        start = int(pageToken or 0)
        chunk = self.uploads[start : start + maxResults]
        nxt = start + maxResults
        resp = {"items": [{"contentDetails": {"videoId": v}} for v in chunk]}
        if nxt < len(self.uploads):
            resp["nextPageToken"] = str(nxt)
        return resp


@pytest.fixture
def fake_youtube():
    return FakeYouTube()
