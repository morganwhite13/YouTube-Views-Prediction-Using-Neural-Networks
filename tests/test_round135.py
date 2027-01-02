"""Round 135: the web app checks uploads as the API does, keeps them in a private per-session
folder (written once), keeps drafts out of the caches, pins a server's model folder, gives
the early-views forecast the CLI's publish time, and shows bad inputs as an error."""

import io
from datetime import datetime, timezone
from pathlib import Path

import pytest
from PIL import Image

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def _app(model, monkeypatch, **env):
    import streamlit as st

    st.cache_data.clear()  # results cached by an earlier test would skip the calls spied on
    monkeypatch.setenv("YTVIEWS_MODEL", str(model))
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return AppTest.from_file(str(APP), default_timeout=90).run()


def _image(fmt="PNG", size=(320, 180)):
    buf = io.BytesIO()
    Image.new("RGB", size, (200, 40, 40)).save(buf, format=fmt)
    return buf.getvalue()


def _uploader(at):
    return next(u for u in at.get("file_uploader") if u.label == "Thumbnail (optional)")


def test_uploads_are_checked_like_the_api_and_kept_privately(trained, monkeypatch):
    at = _app(trained[0], monkeypatch)
    _uploader(at).set_value(("cover.jpg", _image("TIFF"), "image/jpeg")).run()  # renamed TIFF
    assert any("cover.jpg" in e.value for e in at.error)  # was opened: no format allowlist
    _uploader(at).set_value(("big.png", _image(size=(5000, 4000)), "image/png")).run()
    assert any("at most 4096x4096" in e.value for e in at.error)
    _uploader(at).set_value(("ok.png", _image(), "image/png")).run()
    assert not at.exception and not at.error
    folder = Path(at.session_state["upload_dir"])
    saved = list(folder.glob("thumb_*"))
    assert len(saved) == 1 and (folder.stat().st_mode & 0o077) == 0  # not world-readable
    mtime = saved[0].stat().st_mtime_ns
    at.text_input(key="title").set_value("Another title").run()
    assert saved[0].stat().st_mtime_ns == mtime  # written once, not on every rerun


def test_drafts_stay_out_of_the_on_disk_caches(trained, monkeypatch):
    import ytviews.cache as cache
    from ytviews.predictor import Predictor

    seen = []
    real = Predictor.predict

    def spy(self, *a, **k):
        seen.append(cache.in_request())  # True: embeddings, OCR and image stats aren't kept
        return real(self, *a, **k)

    monkeypatch.setattr(Predictor, "predict", spy)
    at = _app(trained[0], monkeypatch)
    at.text_input(key="title").set_value("A secret unreleased title").run()
    assert not at.exception
    assert seen and all(seen)  # were all False: every draft went into the caches


def test_a_server_model_folder_cannot_be_changed_from_the_page(trained, monkeypatch, tmp_path):
    at = _app(trained[0], monkeypatch)
    box = next(t for t in at.text_input if t.label == "Model directory")
    assert box.disabled  # a visitor could point it at any folder, whose pickles then load
    allowed = _app(trained[0], monkeypatch, YTVIEWS_ALLOW_MODEL_PATH="1")
    assert not next(t for t in allowed.text_input if t.label == "Model directory").disabled


def _track_inputs(at):
    return [n for n in at.number_input if n.label in ("Views so far", "Hours since publishing")]


def test_the_forecast_uses_the_cli_publish_time_and_reports_bad_input(trained, monkeypatch):
    from ytviews.predictor import Predictor

    seen = []
    real = Predictor.track

    def spy(self, video, views, age_days, *a, **k):
        seen.append(video.as_of)
        return real(self, video, views, age_days, *a, **k)

    monkeypatch.setattr(Predictor, "track", spy)
    at = _app(trained[0], monkeypatch)
    now = datetime.now(timezone.utc)
    assert seen and abs((seen[-1] - now).total_seconds()) < 120  # was the hour, rounded down
    hours = next(n for n in _track_inputs(at) if n.label == "Hours since publishing")
    assert hours.proto.max <= 36_500 * 24  # 100 million hours raised OverflowError


def test_a_forecast_that_fails_is_an_error_not_a_traceback(trained, monkeypatch):
    from ytviews.predictor import Predictor

    def boom(self, *a, **k):
        raise ValueError("views can't be negative")

    monkeypatch.setattr(Predictor, "track", boom)
    at = _app(trained[0], monkeypatch)
    assert not at.exception
    assert any("Can't forecast" in e.value for e in at.error)
