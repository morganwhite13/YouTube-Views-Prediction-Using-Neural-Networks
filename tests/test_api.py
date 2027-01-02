import base64

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from ytviews.api import create_app  # noqa: E402
from ytviews.synthetic import render_thumbnail  # noqa: E402

VIDEO = {"title": "I Survived 100 Days in Minecraft", "subscribers": 100000, "category_id": "20"}
# With a fixed publish time: without one it is "now", and the prediction moves when the clock
# passes a minute, so tests comparing answers across requests use this one.
STILL = VIDEO | {"published_at": "2030-06-01T15:00:00Z"}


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


@pytest.fixture
def instant_settle(monkeypatch):
    """New model files count as settled once seen by one request (normally 2 s of stillness)."""
    import ytviews.api

    monkeypatch.setattr(ytviews.api, "RELOAD_SETTLE_S", 0.0)


def test_a_model_retrained_in_place_is_served_without_a_restart(
    trained, tmp_path, monkeypatch, instant_settle
):
    import shutil

    import joblib

    model = tmp_path / "m"
    shutil.copytree(trained[0], model)
    client = TestClient(create_app(model))
    first = client.post("/predict", json=STILL).json()["prediction"]["median"]
    # "retrain": same files, but the blend now trusts the network fully
    gbm = joblib.load(model / "gbm.joblib")
    gbm["weight"] = 1.0 if gbm["weight"] != 1.0 else 0.0
    joblib.dump(gbm, model / "gbm.joblib")
    # just written: the save may still be going, so the old model answers
    import ytviews.api

    monkeypatch.setattr(ytviews.api, "RELOAD_SETTLE_S", 2.0)
    assert client.post("/predict", json=STILL).json()["prediction"]["median"] == first
    monkeypatch.setattr(ytviews.api, "RELOAD_SETTLE_S", 0.0)  # ...and now it has settled
    assert client.post("/predict", json=STILL).json()["prediction"]["median"] != first
    shutil.rmtree(model)  # mid-swap: the folder is briefly gone
    assert client.post("/predict", json=VIDEO).status_code == 200  # still serves the last one


def test_a_broken_retrain_keeps_the_working_model_and_is_loaded_once(
    trained, tmp_path, monkeypatch, instant_settle
):
    import shutil

    from ytviews.predictor import Predictor

    model = tmp_path / "m"
    shutil.copytree(trained[0], model)
    client = TestClient(create_app(model))
    assert client.post("/predict", json=VIDEO).status_code == 200
    (model / "model.pt").write_bytes(b"truncated")  # a retrain that died mid-write
    loads = []
    real = Predictor.load
    monkeypatch.setattr(Predictor, "load", lambda *a, **k: loads.append(1) or real(*a, **k))
    for _ in range(4):
        assert client.post("/predict", json=VIDEO).status_code == 200
    assert len(loads) == 1  # tried once, then remembered until the files change again


def test_requests_during_a_reload_are_answered_by_the_working_model(
    trained, tmp_path, monkeypatch, instant_settle
):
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
    loads = []
    real = Predictor.load

    def slow_load(*a, **k):
        loads.append(1)
        time.sleep(1.0)  # long enough for every request to arrive while it runs
        return real(*a, **k)

    monkeypatch.setattr(Predictor, "load", slow_load)

    def timed(_):
        t = time.monotonic()
        code = client.post("/predict", json=VIDEO).status_code
        return code, time.monotonic() - t

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(timed, range(4)))
    assert [code for code, _ in results] == [200] * 4 and len(loads) == 1
    # one request did the load (sleeping 1 s in it); the others didn't wait for it
    times = sorted(t for _, t in results)
    assert all(t < times[-1] - 0.5 for t in times[:3]), times


def test_the_model_fingerprint_sees_copies_that_keep_old_times_and_onnx_exports(tmp_path):
    import os

    from ytviews.predictor import model_stamp

    (tmp_path / "model.pt").write_bytes(b"old")
    before = model_stamp(tmp_path)
    st = (tmp_path / "model.pt").stat()
    (tmp_path / "model.pt").write_bytes(b"new")
    os.utime(tmp_path / "model.pt", ns=(st.st_atime_ns, st.st_mtime_ns))  # like `rsync -a`
    after_copy = model_stamp(tmp_path)
    assert after_copy != before
    (tmp_path / "network.onnx").write_bytes(b"graph")  # `ytviews export-onnx`
    assert model_stamp(tmp_path) != after_copy


def test_a_retrain_finished_before_the_next_request_is_served_by_it(trained, tmp_path, monkeypatch):
    import shutil

    import joblib

    import ytviews.api

    model = tmp_path / "m"
    shutil.copytree(trained[0], model)
    client = TestClient(create_app(model))
    first = client.post("/predict", json=STILL).json()["prediction"]["median"]
    gbm = joblib.load(model / "gbm.joblib")
    gbm["weight"] = 1.0 if gbm["weight"] != 1.0 else 0.0
    joblib.dump(gbm, model / "gbm.joblib")
    monkeypatch.setattr(ytviews.api, "model_files_age", lambda path: 3600.0)  # saved overnight
    second = client.post("/predict", json=STILL).json()["prediction"]["median"]
    assert second != first
    # a file time in the future (clock skew) doesn't count as finished: wait as usual
    joblib.dump(gbm | {"weight": 0.5}, model / "gbm.joblib")
    monkeypatch.setattr(ytviews.api, "model_files_age", lambda path: -300.0)
    assert client.post("/predict", json=STILL).json()["prediction"]["median"] == second


def test_old_files_are_not_loaded_at_once_when_others_went_missing(trained, tmp_path, monkeypatch):
    import shutil

    import ytviews.api
    from ytviews.predictor import Predictor

    model = tmp_path / "m"
    shutil.copytree(trained[0], model)
    client = TestClient(create_app(model))
    assert client.post("/predict", json=VIDEO).status_code == 200
    loads = []
    real = Predictor.load
    monkeypatch.setattr(Predictor, "load", lambda *a, **k: loads.append(1) or real(*a, **k))
    monkeypatch.setattr(ytviews.api, "model_files_age", lambda path: 3600.0)
    (model / "gbm.joblib").unlink()  # a save or swap under way: the rest look old
    assert client.post("/predict", json=VIDEO).status_code == 200
    assert loads == []  # waits for the files to settle instead of loading a network without GBM


def test_an_unavailable_model_is_not_reloaded_on_every_request(trained, tmp_path, monkeypatch):
    import shutil

    import joblib

    from ytviews.predictor import Predictor

    model = tmp_path / "m"
    shutil.copytree(trained[0], model)
    fb = joblib.load(model / "features.joblib")
    fb.feature_names_ = fb.feature_names_[:-1]  # an older feature set
    joblib.dump(fb, model / "features.joblib")
    loads = []
    real = Predictor.load
    monkeypatch.setattr(Predictor, "load", lambda *a, **k: loads.append(1) or real(*a, **k))
    client = TestClient(create_app(model))
    for _ in range(3):
        assert client.post("/predict", json=VIDEO).status_code == 503
    assert len(loads) == 1


def test_a_model_that_changes_during_its_load_is_not_kept(
    trained, tmp_path, monkeypatch, instant_settle
):
    import shutil

    import joblib

    from ytviews.predictor import Predictor

    model = tmp_path / "m"
    shutil.copytree(trained[0], model)
    client = TestClient(create_app(model))
    first = client.post("/predict", json=STILL).json()["prediction"]["median"]
    gbm = joblib.load(model / "gbm.joblib")
    gbm["weight"] = 1.0 if gbm["weight"] != 1.0 else 0.0
    joblib.dump(gbm, model / "gbm.joblib")
    assert client.post("/predict", json=STILL).json()["prediction"]["median"] == first  # seen
    real = Predictor.load
    calls = []

    def load_while_a_save_lands(*a, **k):
        calls.append(1)
        loaded = real(*a, **k)
        (model / "meta.json").write_text((model / "meta.json").read_text())  # written meanwhile
        return loaded

    monkeypatch.setattr(Predictor, "load", load_while_a_save_lands)
    # the load saw files that changed under it: the working model answers instead
    assert client.post("/predict", json=STILL).json()["prediction"]["median"] == first
    assert calls == [1]
    monkeypatch.setattr(Predictor, "load", real)
    # the files that landed during the load are new files: seen, then loaded once settled
    assert client.post("/predict", json=STILL).json()["prediction"]["median"] == first
    assert client.post("/predict", json=STILL).json()["prediction"]["median"] != first


def _image_b64(fmt, **save):
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (64, 36), (200, 40, 40)).save(buf, format=fmt, **save)
    return base64.b64encode(buf.getvalue()).decode()


def test_only_jpeg_png_and_webp_thumbnails_are_accepted(client):
    for fmt in ("JPEG", "PNG", "WEBP"):
        r = client.post("/predict", json=VIDEO | {"thumbnail_base64": _image_b64(fmt)})
        assert r.status_code == 200, (fmt, r.text)
    for fmt in ("TIFF", "BMP"):  # Pillow opens these (and EPS, PSD...); the API mustn't
        r = client.post("/predict", json=VIDEO | {"thumbnail_base64": _image_b64(fmt)})
        assert r.status_code == 422 and "JPEG, PNG or WebP" in r.text


def test_a_truncated_jpeg_is_422_everywhere(client):
    import io

    import numpy as np
    from PIL import Image

    noise = np.random.default_rng(0).integers(0, 255, (360, 640, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(noise).save(buf, format="JPEG", quality=95)
    raw = buf.getvalue()
    cut = base64.b64encode(raw[: len(raw) // 2]).decode()  # the header parses; the pixels don't
    for path in ("/predict", "/thumbnail-tips"):
        r = client.post(path, json=VIDEO | {"thumbnail_base64": cut})
        assert r.status_code == 422, (path, r.status_code, r.text)


def test_a_non_ascii_api_key_is_401_not_500(trained):
    model, _ = trained
    c = TestClient(create_app(model, api_key="s3cret"))
    assert c.get("/model", headers={"X-API-Key": b"caf\xe9"}).status_code == 401  # raw bytes
    accented = TestClient(create_app(model, api_key="s3cr\xe9t"))  # a non-ASCII configured key
    assert accented.get("/model", headers={"X-API-Key": b"wrong"}).status_code == 401


def test_unavailable_responses_are_fresh_each_time(tmp_path):
    c = TestClient(create_app(tmp_path))
    first = c.post("/predict", json=VIDEO)
    second = c.post("/predict", json=VIDEO)
    assert first.status_code == second.status_code == 503
    assert first.json() == second.json()


def test_a_model_without_its_onnx_export_says_so(trained, tmp_path, monkeypatch):
    import shutil

    model = tmp_path / "model"
    shutil.copytree(trained[0], model)
    monkeypatch.setenv("YTVIEWS_BACKEND", "onnx")
    r = TestClient(create_app(model)).get("/model")
    assert r.status_code == 503 and "export-onnx" in r.json()["detail"]
    assert str(tmp_path) not in r.text  # no server paths


def test_a_model_from_an_incompatible_ytviews_is_503_with_a_reason(trained, tmp_path):
    import shutil

    model = tmp_path / "model"
    shutil.copytree(trained[0], model)
    (model / "features.joblib").write_bytes(b"saved by a ytviews whose classes changed")
    r = TestClient(create_app(model)).get("/model")
    assert r.status_code == 503 and "older ytviews" in r.json()["detail"]


def test_all_zero_predictions_still_give_valid_json():
    import pandas as pd

    from ytviews.api import _records

    df = pd.DataFrame({"median": [0.0, 0.0]}).assign(vs_best=lambda d: d["median"] / 0.0)
    assert _records(df) == [{"median": 0.0, "vs_best": None}] * 2
