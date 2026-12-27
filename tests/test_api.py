import base64

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from ytviews.api import create_app  # noqa: E402
from ytviews.synthetic import render_thumbnail  # noqa: E402

VIDEO = {"title": "I Survived 100 Days in Minecraft", "subscribers": 100000, "category_id": "20"}


@pytest.fixture(scope="module")
def client(trained):
    model, _ = trained
    return TestClient(create_app(model))


def test_health_and_model(client):
    assert client.get("/health").json()["status"] == "ok"
    info = client.get("/model").json()
    assert "ytviews (ours)" in info["metrics"]


def test_predict(client, tmp_path):
    thumb = tmp_path / "t.jpg"
    render_thumbnail(1.0, 0.3, 0, thumb)
    body = VIDEO | {"thumbnail_base64": base64.b64encode(thumb.read_bytes()).decode()}
    r = client.post("/predict", json=body)
    assert r.status_code == 200, r.text
    pred = r.json()["prediction"]
    assert pred["low"] <= pred["median"] <= pred["high"]
    assert len(r.json()["trajectory"]) == 8


def test_bad_thumbnail_is_422(client):
    r = client.post("/predict", json=VIDEO | {"thumbnail_base64": "not base64!!"})
    assert r.status_code == 422


def test_compare_explain_suggest(client):
    r = client.post("/compare", json={"video": VIDEO, "titles": ["A", "B title"]})
    assert r.status_code == 200 and len(r.json()["ranking"]) == 2
    r = client.post("/explain", json=VIDEO)
    assert r.status_code == 200 and r.json()["effects"]
    r = client.post("/suggest", json={"video": VIDEO})
    # the draft plus its rewrites (a sentence-style draft gets only ones that wrap a sentence)
    assert r.status_code == 200 and len(r.json()["ranking"]) >= 3


def test_missing_model_is_503(tmp_path):
    r = TestClient(create_app(tmp_path)).post("/predict", json=VIDEO)
    assert r.status_code == 503


def test_model_from_an_older_feature_set_is_503_with_a_reason(trained, tmp_path):
    import shutil

    import joblib

    model = tmp_path / "old"
    shutil.copytree(trained[0], model)
    fb = joblib.load(model / "features.joblib")
    fb.feature_names_ = fb.feature_names_[:-1]
    joblib.dump(fb, model / "features.joblib")
    client = TestClient(create_app(model))
    r = client.post("/predict", json=VIDEO)
    assert r.status_code == 503 and "older ytviews" in r.json()["detail"]
    shutil.rmtree(model)
    shutil.copytree(trained[0], model)  # retrained in place: served without a restart
    assert client.post("/predict", json=VIDEO).status_code == 200


def test_track_and_publish_times(client):
    r = client.post("/track", json={"video": VIDEO, "observed_views": 5000, "observed_hours": 12})
    assert r.status_code == 200, r.text
    assert r.json()["forecast"]
    r = client.post("/publish-times", json={"video": VIDEO, "timezone": "Asia/Tokyo"})
    assert r.status_code == 200 and len(r.json()["slots"]) == 168
    r = client.post("/publish-times", json={"video": VIDEO, "timezone": "Mars/Base"})
    assert r.status_code == 422


def test_api_key_is_required_when_configured(trained):
    model, _ = trained
    c = TestClient(create_app(model, api_key="s3cret"))
    assert c.get("/health").status_code == 200  # liveness stays open
    assert c.post("/predict", json=VIDEO).status_code == 401
    assert c.post("/predict", json=VIDEO, headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.get("/model", headers={"X-API-Key": "s3cret"}).status_code == 200
    assert c.post("/predict", json=VIDEO, headers={"X-API-Key": "s3cret"}).status_code == 200


def test_input_limits_and_image_validation(client):
    assert client.post("/predict", json=VIDEO | {"title": "x" * 301}).status_code == 422
    assert client.post("/predict", json=VIDEO | {"age_days": 10_000}).status_code == 422
    not_image = base64.b64encode(b"definitely not a jpeg").decode()
    r = client.post("/predict", json=VIDEO | {"thumbnail_base64": not_image})
    assert r.status_code == 422 and "image" in r.text
    r = client.post("/compare", json={"video": VIDEO, "titles": ["ok"] * 51})
    assert r.status_code == 422


def test_paid_llm_suggestions_are_opt_in(trained):
    model, _ = trained
    off = TestClient(create_app(model, allow_llm=False))
    r = off.post("/suggest", json={"video": VIDEO, "use_llm": True})
    assert r.status_code == 403
    assert off.post("/suggest", json={"video": VIDEO}).status_code == 200


def test_cors_origins(trained):
    model, _ = trained
    c = TestClient(create_app(model, cors_origins=["https://example.com"]))
    r = c.options(
        "/predict",
        headers={"Origin": "https://example.com", "Access-Control-Request-Method": "POST"},
    )
    assert r.headers.get("access-control-allow-origin") == "https://example.com"


def test_huge_dimension_images_are_refused_before_decoding(client):
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("1", (12000, 12000)).save(buf, "PNG", optimize=True)  # 144 MP in ~18 KB
    assert len(buf.getvalue()) < 100_000
    body = VIDEO | {"thumbnail_base64": base64.b64encode(buf.getvalue()).decode()}
    r = client.post("/predict", json=body)
    assert r.status_code == 413 and "4096x4096" in r.text


def test_thumbnail_tips_endpoint(client, tmp_path):
    thumb = tmp_path / "t.jpg"
    render_thumbnail(-0.5, 0.3, 0, thumb)
    body = VIDEO | {"thumbnail_base64": base64.b64encode(thumb.read_bytes()).decode()}
    r = client.post("/thumbnail-tips", json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    assert len(out["ranking"]) == 9 and "thumbnail" not in out["ranking"][0]  # no temp paths
    assert {"edit", "median", "vs_original"} <= set(out["ranking"][0])
    if out["best_edit"] != "original":
        assert base64.b64decode(out["best_image_base64"])[:2] == b"\xff\xd8"  # a JPEG
    assert client.post("/thumbnail-tips", json=VIDEO).status_code == 422


def _age(folder, seconds=60):
    """Back-date a saved model's files, as if the save finished a while ago."""
    import os
    import time

    for f in folder.iterdir():
        t = time.time() - seconds
        os.utime(f, (t, t))


def test_a_model_retrained_in_place_is_served_without_a_restart(trained, tmp_path):
    import shutil

    import joblib

    model = tmp_path / "m"
    shutil.copytree(trained[0], model)
    client = TestClient(create_app(model))
    first = client.post("/predict", json=VIDEO).json()["prediction"]["median"]
    # "retrain": same files, but the blend now trusts the network fully
    gbm = joblib.load(model / "gbm.joblib")
    gbm["weight"] = 1.0 if gbm["weight"] != 1.0 else 0.0
    joblib.dump(gbm, model / "gbm.joblib")
    # just written: the save may still be going, so the old model answers
    assert client.post("/predict", json=VIDEO).json()["prediction"]["median"] == first
    _age(model)
    assert client.post("/predict", json=VIDEO).json()["prediction"]["median"] != first
    shutil.rmtree(model)  # mid-swap: the folder is briefly gone
    assert client.post("/predict", json=VIDEO).status_code == 200  # still serves the last one


def test_a_broken_retrain_keeps_the_working_model_and_is_loaded_once(
    trained, tmp_path, monkeypatch
):
    import shutil

    from ytviews.predictor import Predictor

    model = tmp_path / "m"
    shutil.copytree(trained[0], model)
    client = TestClient(create_app(model))
    assert client.post("/predict", json=VIDEO).status_code == 200
    (model / "model.pt").write_bytes(b"truncated")  # a retrain that died mid-write
    _age(model)
    loads = []
    real = Predictor.load
    monkeypatch.setattr(Predictor, "load", lambda *a, **k: loads.append(1) or real(*a, **k))
    for _ in range(3):
        assert client.post("/predict", json=VIDEO).status_code == 200
    assert len(loads) == 1  # tried once, then remembered until the files change again


def test_concurrent_requests_after_a_retrain_load_the_model_once(trained, tmp_path, monkeypatch):
    import shutil
    import time
    from concurrent.futures import ThreadPoolExecutor

    import joblib

    from ytviews.predictor import Predictor

    model = tmp_path / "m"
    shutil.copytree(trained[0], model)
    client = TestClient(create_app(model))
    assert client.post("/predict", json=VIDEO).status_code == 200
    gbm = joblib.load(model / "gbm.joblib")
    joblib.dump(gbm, model / "gbm.joblib")  # retrained in place
    _age(model)
    loads = []
    real = Predictor.load

    def slow_load(*a, **k):
        loads.append(1)
        time.sleep(0.3)  # long enough for every request to arrive while it runs
        return real(*a, **k)

    monkeypatch.setattr(Predictor, "load", slow_load)
    with ThreadPoolExecutor(4) as pool:
        codes = list(pool.map(lambda _: client.post("/predict", json=VIDEO).status_code, range(4)))
    assert codes == [200] * 4 and len(loads) == 1
