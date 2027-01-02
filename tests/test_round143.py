"""Round 143: the ONNX backend. `update` judges the current model with PyTorch whatever
YTVIEWS_BACKEND says (a missing export read as "no model", skipping the keep-better gate);
a model whose encoders need PyTorch is refused at load without it; an export whose
predictions differ is removed; another model's graph beside network.json is refused; an
export stopped half way leaves the old one whole; onnxruntime's threads are bounded."""

import shutil
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")

from ytviews.cli import app  # noqa: E402
from ytviews.onnx_backend import ONNX_FILE, OnnxNetwork, export_onnx, session_threads  # noqa: E402
from ytviews.predictor import Predictor, _check_onnx_encoders  # noqa: E402

runner = CliRunner()


@pytest.fixture
def exported(trained, tmp_path):
    model = tmp_path / "model"
    shutil.copytree(trained[0], model)
    export_onnx(model)
    return model


def test_update_judges_the_current_model_with_pytorch(trained, synthetic_db, tmp_path,
                                                      monkeypatch):  # fmt: skip
    model = tmp_path / "model"
    shutil.copytree(trained[0], model)  # no ONNX export
    monkeypatch.setenv("YTVIEWS_BACKEND", "onnx")
    r = runner.invoke(app, ["update", "--db", str(synthetic_db), "--model", str(model),
                            "--no-fetch", "--no-enrich", "--retrain", "auto",
                            "--reports", str(tmp_path / "r")])  # fmt: skip
    assert r.exit_code == 0, r.output
    assert "no model at" not in r.output  # was: retrained and promoted without the gate


def test_encoders_that_need_pytorch_are_refused_at_load(monkeypatch):
    import importlib.util

    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None)
    with pytest.raises(ImportError, match="text encoder 'sbert'"):
        _check_onnx_encoders(SimpleNamespace(encoder_kind="sbert", image_kind="stats"))
    _check_onnx_encoders(SimpleNamespace(encoder_kind="tfidf", image_kind="stats+ocr"))


def test_an_export_that_differs_is_removed(trained, tmp_path, monkeypatch):
    model = tmp_path / "model"
    shutil.copytree(trained[0], model)
    real = OnnxNetwork.predict_quantiles

    def off(self, x, calibrated=True):
        return real(self, x, calibrated) + 0.5

    monkeypatch.setattr(OnnxNetwork, "predict_quantiles", off)
    r = runner.invoke(app, ["export-onnx", "--model", str(model)])
    assert r.exit_code != 0 and "differ" in r.output  # was "Wrote ..." and exit 0
    assert not (model / ONNX_FILE).exists()


def test_another_models_graph_is_refused(exported, tmp_path):
    with open(exported / ONNX_FILE, "ab") as f:
        f.write(b"\0")  # not this export's graph any more
    with pytest.raises(FileNotFoundError, match="earlier version"):
        Predictor.load(exported, backend="onnx")


def test_an_export_stopped_half_way_leaves_the_old_one(exported, monkeypatch):
    import torch

    def broken(model, args, path, **kw):
        with open(path, "wb") as f:
            f.write(b"half a graph")
        raise KeyboardInterrupt

    monkeypatch.setattr(torch.onnx, "export", broken)
    with pytest.raises(KeyboardInterrupt):
        export_onnx(exported)
    Predictor.load(exported, backend="onnx").predict([])  # was a truncated graph: unloadable


def test_onnx_threads_are_bounded(monkeypatch):
    monkeypatch.delenv("YTVIEWS_ONNX_THREADS", raising=False)
    assert 1 <= session_threads() <= 4
    monkeypatch.setenv("YTVIEWS_ONNX_THREADS", "2")
    assert session_threads() == 2
