"""Round 170: the API and the Streamlit app. A first model load that failed for a passing
reason is retried; thumbnail tips keep a phone photo upright. The app keeps the last good
model as loaded, backs off from files that don't load, draws the later tabs when Claude is
busy, sweeps old temp files, and has the API's limits."""

import os
import shutil
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

import ytviews.api  # noqa: E402
from ytviews.api import create_app  # noqa: E402
from ytviews.predictor import Predictor  # noqa: E402

VIDEO = {"title": "I Survived 100 Days in Minecraft", "subscribers": 100000, "category_id": "20"}
ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "streamlit_app.py"


def test_a_first_load_that_failed_for_a_passing_reason_is_retried(trained, monkeypatch):
    real, calls = Predictor.load, []

    def flaky(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise MemoryError  # short of memory at start-up
        return real(*a, **k)

    monkeypatch.setattr(Predictor, "load", flaky)
    client = TestClient(create_app(trained[0]))
    assert client.post("/predict", json=VIDEO).status_code == 503
    assert client.post("/predict", json=VIDEO).status_code == 503  # not retried per request
    assert len(calls) == 1
    monkeypatch.setattr(ytviews.api, "RETRY_FAILED_S", 0.0)  # a while later
    assert client.post("/predict", json=VIDEO).status_code == 200  # was 503 until a restart


def test_thumbnail_tips_keep_a_phone_photo_upright(tmp_path):
    from PIL import Image

    from ytviews.planner import thumbnail_tips

    img = Image.new("RGB", (64, 32), "red")
    exif = img.getexif()
    exif[0x0112] = 6  # Orientation: rotate 90 degrees to show upright
    path = tmp_path / "phone.jpg"
    img.save(path, exif=exif)

    class Stub:
        features = type("F", (), {"uses_thumbnails": True})()

        def compare_thumbnails(self, video, paths):
            ones = np.ones(len(paths))
            return pd.DataFrame({"thumbnail": paths, "median": ones, "low": ones, "high": ones})

    tips = thumbnail_tips(Stub(), None, str(path), tmp_path / "out")
    edit = tips.loc[tips["edit"] != "original", "thumbnail"].iloc[0]
    with Image.open(edit) as out:
        assert out.size == (32, 64)  # was (64, 32): scored and shown sideways


# ---------------------------------------------------------------- the Streamlit app
def _app(monkeypatch, model, **env):
    st = pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    st.cache_resource.clear()
    st.cache_data.clear()
    monkeypatch.setenv("YTVIEWS_MODEL", str(model))
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return AppTest.from_file(str(APP), default_timeout=60)


def _age(folder: Path, seconds: float) -> None:
    t = time.time() - seconds
    for f in folder.iterdir():
        os.utime(f, (t, t))


SETTLE = 2.5  # the app uses new files once unchanged (change times too) for 2 s


def _counting_load(monkeypatch, hook=None):
    real, calls = Predictor.load, []

    def load(path, *a, **k):
        calls.append(str(path))
        out = real(path, *a, **k)
        if hook:
            hook(len(calls))
        return out

    monkeypatch.setattr(Predictor, "load", load)
    return calls


def test_the_app_backs_off_from_model_files_that_dont_load(trained, monkeypatch, tmp_path):
    model = tmp_path / "m"
    shutil.copytree(trained[0], model)
    _age(model, 3600)
    at = _app(monkeypatch, model).run()
    calls = _counting_load(monkeypatch)
    weights = model / "model.pt"
    weights.write_bytes(weights.read_bytes()[:100])  # broken new files, settled
    time.sleep(SETTLE)
    for _ in range(3):
        at.run()
    assert not at.exception
    assert len(calls) == 1  # was 3: loaded again on every rerun


def test_the_app_keeps_its_good_model_as_loaded(trained, monkeypatch, tmp_path):
    model = tmp_path / "m"
    shutil.copytree(trained[0], model)
    _age(model, 3600)
    at = _app(monkeypatch, model).run()

    def changes_meanwhile(n):  # the new files change again while they load
        if n == 1:
            _age(model, 30)

    calls = _counting_load(monkeypatch, changes_meanwhile)
    _age(model, 60)  # retrained
    time.sleep(SETTLE)  # settled
    at.run()
    assert not at.exception
    assert len(calls) == 1  # was 2: the "good" key reloaded from the changed files


def test_the_later_tabs_are_drawn_when_claude_is_busy(trained, monkeypatch):
    real = threading.BoundedSemaphore

    def busy(n):  # every slot taken by other visitors
        s = real(1)
        s.acquire()
        return s

    monkeypatch.setattr(threading, "BoundedSemaphore", busy)
    at = _app(monkeypatch, trained[0], YTVIEWS_ALLOW_LLM="1", YTVIEWS_APP_ALLOW_LLM="1").run()
    next(t for t in at.toggle if "ideas" in t.label).set_value(True)
    next(b for b in at.button if b.label == "Suggest titles").click().run()
    assert any("busy" in w.value for w in at.warning)
    assert any("Best slot" in m.value for m in at.markdown)  # was: the tab left blank


def test_the_app_sweeps_old_temp_files(trained, monkeypatch, tmp_path):
    import tempfile

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    old, new = tmp_path / "ytviews_app_old", tmp_path / "ytviews_app_new"
    old.mkdir()
    new.mkdir()
    drafts = tmp_path / "ytviews-drafts-abc.json"
    drafts.write_text("{}")
    t = time.time() - 3 * 86_400
    for p in (old, drafts):
        os.utime(p, (t, t))
    at = _app(monkeypatch, trained[0]).run()
    assert not at.exception
    assert not old.exists() and not drafts.exists() and new.exists()  # were kept forever


def test_the_app_has_the_apis_limits(trained, monkeypatch):
    at = _app(monkeypatch, trained[0]).run()
    assert at.text_input(key="title").proto.max_chars == 300
    at.text_area(key="candidates").set_value("\n".join(f"Title {i}" for i in range(60))).run()
    assert any("first 50 titles" in w.value for w in at.warning)
    config = (ROOT / ".streamlit" / "config.toml").read_text()
    assert "maxUploadSize = 2" in config  # was Streamlit's 200 MB
