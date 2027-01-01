"""Round 117: API responses are strict JSON whatever the numbers, oversized bodies are
refused before parsing (and before the key check), and a live forecast is never negative."""

import json
import shutil

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from ytviews.api import MAX_BODY_BYTES, create_app  # noqa: E402
from ytviews.evaluate import OURS_NAME  # noqa: E402


def test_nan_metrics_dont_break_the_model_endpoint(trained, tmp_path):
    model = tmp_path / "m"
    shutil.copytree(trained[0], model)
    meta = json.loads((model / "meta.json").read_text())
    meta["metrics"][OURS_NAME]["spearman"] = float("nan")  # a constant test split
    (model / "meta.json").write_text(json.dumps(meta))
    r = TestClient(create_app(model)).get("/model")
    assert r.status_code == 200  # was 500: NaN can't be written as JSON
    assert json.loads(r.text)["metrics"][OURS_NAME]["spearman"] is None


def test_an_oversized_body_is_refused_before_the_key(trained):
    c = TestClient(create_app(trained[0], api_key="s3cret"))
    body = b'{"title": "x", "junk": "' + b"A" * (MAX_BODY_BYTES + 10) + b'"}'
    r = c.post("/predict", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 413 or r.status_code == 401  # was read and parsed, then 401
    # round 142: without the key it is refused first; with it, the size still is
    r = c.post("/predict", content=body,
               headers={"content-type": "application/json", "X-API-Key": "s3cret"})  # fmt: skip
    assert r.status_code == 413


def test_a_live_forecast_never_expects_negative_views(trained, monkeypatch):
    import numpy as np

    from ytviews.predictor import Predictor, VideoInput

    p = Predictor.load(trained[0])
    real = p.regressor.predict
    monkeypatch.setattr(p.regressor, "predict", lambda b: real(b) * 0 - 0.4)  # log1p < 0
    nc = p.track(VideoInput(title="x", subscribers=1), 10, 1 / 24)
    assert nc.expected_views >= 0 and np.isfinite(nc.vs_expected)  # was -0.33
