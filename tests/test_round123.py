"""Round 123: an ONNX export copied over with a retrained model is refused; export-onnx on an
old PyTorch says so; an empty batch predicts nothing; update exports a retrained model again."""

import json
import shutil

import pytest

from ytviews.predictor import Predictor


def test_an_empty_batch_predicts_nothing(trained):
    assert Predictor.load(trained[0]).predict([]) == []  # was KeyError 'published_at'


def test_an_old_pytorch_gets_a_clear_error(monkeypatch, tmp_path):
    import torch

    from ytviews.onnx_backend import _torch_version, export_onnx

    assert _torch_version("2.4.1+cu121") == (2, 4) and _torch_version("2.16.0") == (2, 16)
    monkeypatch.setattr(torch, "__version__", "2.3.0")
    with pytest.raises(ImportError, match="2.5 or later"):  # was TypeError from torch
        export_onnx(tmp_path)


def test_a_stale_export_is_refused(trained, tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from ytviews.onnx_backend import ONNX_META_FILE, export_onnx

    model = tmp_path / "model"
    shutil.copytree(trained[0], model)
    export_onnx(model)
    assert Predictor.load(model, backend="onnx").predict([]) == []
    assert json.loads((model / ONNX_META_FILE).read_text())["model_sha1"]
    # a retrained network copied in over the old folder, export left behind
    (model / "model.pt").write_bytes((model / "model.pt").read_bytes() + b"\0")
    with pytest.raises(FileNotFoundError, match="export-onnx"):
        Predictor.load(model, backend="onnx")


def test_update_exports_again(tmp_path, monkeypatch):
    from ytviews import cli, onnx_backend

    model = tmp_path / "m"
    model.mkdir()
    done = []
    monkeypatch.setattr(onnx_backend, "export_onnx", lambda m: done.append(m))
    cli._reexport_onnx(model, had_export=True)
    cli._reexport_onnx(model, had_export=False)
    assert done == [model]
