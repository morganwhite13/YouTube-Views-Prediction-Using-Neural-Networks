"""The data commands end to end, offline: collect, refresh, thumbnails and import-legacy."""

import json
import urllib.request

from typer.testing import CliRunner

from ytviews import cli
from ytviews.cli import app
from ytviews.store import VideoStore
from ytviews.youtube import YouTubeClient

runner = CliRunner()


def _use(monkeypatch, service, budget=None):
    monkeypatch.setattr(
        cli, "_client",
        lambda quota_budget: YouTubeClient(service=service, quota_budget=budget or quota_budget),
    )  # fmt: skip


def test_collect_then_refresh(fake_youtube, tmp_path, monkeypatch):
    from ytviews import youtube

    db = str(tmp_path / "d.db")
    _use(monkeypatch, fake_youtube)
    r = runner.invoke(app, ["collect", "--db", db, "--channel", "UC1", "--trending",
                            "--query", "minecraft", "--videos-per-channel", "10"])  # fmt: skip
    assert r.exit_code == 0, r.output
    with VideoStore(db) as store:
        before = store.counts()
    assert before["videos"] > 0 and before["channels"] == 1

    monkeypatch.setattr(youtube, "utcnow_iso", lambda: "2099-01-01T00:00:00+00:00")
    r = runner.invoke(app, ["refresh", "--db", db])
    assert r.exit_code == 0 and f"Refreshed {before['videos']} videos" in r.output, r.output
    with VideoStore(db) as store:
        # one new snapshot per video (collect may have stored a video twice across a second)
        assert store.counts()["snapshots"] == before["snapshots"] + before["videos"]


def test_collect_stops_cleanly_when_the_quota_runs_out(fake_youtube, tmp_path, monkeypatch):
    db = str(tmp_path / "d.db")
    _use(monkeypatch, fake_youtube, budget=2)
    r = runner.invoke(app, ["collect", "--db", db, "--channel", "UC1"])
    assert r.exit_code == 0 and "Stopped early" in r.output, r.output


def test_thumbnails_command_downloads_to_the_db_folder(fake_youtube, tmp_path, monkeypatch):
    from ytviews.collect import collect_channels
    from ytviews.images import thumbnail_dir_for

    db = tmp_path / "d.db"
    with VideoStore(db) as store:
        collect_channels(YouTubeClient(service=fake_youtube), store, ["UC1"],
                         max_videos_per_channel=2)  # fmt: skip
        with store.conn:
            store.conn.execute(
                "UPDATE videos SET thumbnail_url = 'https://img.example/' || video_id"
            )

    import io

    from PIL import Image

    jpeg = io.BytesIO()
    Image.new("RGB", (8, 8)).save(jpeg, "JPEG")  # a real image: other bodies aren't saved

    class Response:
        def read(self):
            return jpeg.getvalue()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: Response())
    r = runner.invoke(app, ["thumbnails", "--db", str(db)])
    assert r.exit_code == 0 and "Downloaded 2 thumbnails" in r.output, r.output
    assert len(list(thumbnail_dir_for(db).glob("*.jpg"))) == 2


def test_import_legacy_reports_what_it_imported(tmp_path):
    legacy = tmp_path / "old.json"
    legacy.write_text(json.dumps([{
        "videoId": "x1", "title": "I Survived 100 Days", "description": "d", "channelTitle": "C",
        "channelId": "UCx", "subscriberCount": 1000, "categoryId": "20",
        "publishedAt": "2023-06-01T00:00:00Z",
        "views": 12345,
    }]))  # fmt: skip
    r = runner.invoke(app, ["import-legacy", str(legacy), "--db", str(tmp_path / "d.db"),
                            "--fetched-at", "2023-12-01T00:00:00+00:00"])  # fmt: skip
    assert r.exit_code == 0, r.output
    assert "imported 1 videos" in r.output
    assert "'videos': 1" in r.output and "'channels': 1" in r.output
