"""Round 65: the API keeps no caller data, validates history, loads a broken model once;
saves are all-or-nothing."""

import base64
import json

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from ytviews import cache, images  # noqa: E402
from ytviews.api import create_app  # noqa: E402
from ytviews.predictor import Predictor  # noqa: E402
from ytviews.synthetic import render_thumbnail  # noqa: E402

VIDEO = {"title": "I Survived 100 Days in Minecraft", "subscribers": 100000, "category_id": "20"}


def test_ages_must_match_the_recent_views(trained):
    model, _ = trained
    bad = VIDEO | {"recent_video_views": [50000, 8000, 9000], "recent_video_age_days": [2, 9]}
    assert TestClient(create_app(model)).post("/predict", json=bad).status_code == 422


def test_requests_leave_nothing_in_the_caches(trained, tmp_path, monkeypatch):
    model, _ = trained
    monkeypatch.setenv("YTVIEWS_CACHE_DIR", str(tmp_path / "cache"))
    images._STATS_MEMO.clear()
    path = tmp_path / "t.jpg"
    render_thumbnail(1.0, 0.3, 5, path)
    thumb = base64.b64encode(path.read_bytes()).decode()
    seen = []
    real = cache.enabled
    monkeypatch.setattr(cache, "enabled", lambda: seen.append(real()) or real())
    r = TestClient(create_app(model)).post("/predict", json=VIDEO | {"thumbnail_base64": thumb})
    assert r.status_code == 200
    assert not any(seen)  # every cache lookup during the request was told "off"
    assert not images._STATS_MEMO
    assert not cache.in_request()  # back to normal outside requests


def test_a_model_that_fails_to_load_is_not_reloaded_per_request(trained, tmp_path, monkeypatch):
    import shutil

    model, _ = trained
    shutil.copytree(model, tmp_path / "m")
    loads = []

    def broken(path, backend=None):
        loads.append(path)
        raise ImportError("onnxruntime is not installed")

    monkeypatch.setattr(Predictor, "load", classmethod(lambda cls, p, backend=None: broken(p)))
    client = TestClient(create_app(tmp_path / "m"))
    codes = [client.post("/predict", json=VIDEO).status_code for _ in range(3)]
    assert codes == [503, 503, 503] and len(loads) == 1


def test_a_save_that_fails_part_way_leaves_the_old_model(trained, tmp_path, monkeypatch):
    import shutil

    model, _ = trained
    shutil.copytree(model, tmp_path / "m")
    before = {p.name: p.read_bytes() for p in (tmp_path / "m").iterdir() if p.is_file()}
    p = Predictor.load(tmp_path / "m")
    p.meta = dict(p.meta, note="new")

    real_dump = __import__("joblib").dump

    def full_disk(obj, target, *a, **k):  # the network is written, then the disk fills
        if str(target).endswith("features.joblib"):
            raise OSError(28, "No space left on device")
        return real_dump(obj, target, *a, **k)

    monkeypatch.setattr("ytviews.predictor.joblib.dump", full_disk)
    with pytest.raises(OSError):
        p.save(tmp_path / "m")
    after = {p.name: p.read_bytes() for p in (tmp_path / "m").iterdir() if p.is_file()}
    assert after == before
    assert "note" not in json.loads((tmp_path / "m" / "meta.json").read_text(encoding="utf-8"))
    assert not [q for q in tmp_path.iterdir() if ".saving-" in q.name]  # no leftovers
