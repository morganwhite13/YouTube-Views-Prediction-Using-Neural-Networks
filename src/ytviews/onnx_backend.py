"""Run the network with ONNX Runtime instead of PyTorch.

``ytviews export-onnx models/latest`` writes ``network.onnx`` (the whole ensemble as one graph,
with its weights in ``network.onnx.data``) and ``network.json`` (its output scaling and
calibration) next to the model; deploy the whole model folder. Then
``Predictor.load(path, backend="onnx")`` (or ``YTVIEWS_BACKEND=onnx``) predicts without
importing PyTorch: a much smaller install for serving (``pip install onnxruntime`` instead of
torch), and usually faster on CPU. LightGBM, the feature pipeline and the calibration are
unchanged, so predictions match the PyTorch ones to float32 precision.

Serving without PyTorch needs a model trained with the offline encoders (``--text-encoder
tfidf``, ``--image-encoder stats``): sentence-transformers and CLIP are PyTorch models.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .intervals import widen

ONNX_FILE = "network.onnx"
ONNX_META_FILE = "network.json"
MIN_TORCH = (2, 5)  # torch.onnx.export(dynamo=True, dynamic_shapes=...)


ONNX_DATA_FILE = ONNX_FILE + ".data"
EXPORT_FILES = (ONNX_DATA_FILE, ONNX_FILE, ONNX_META_FILE)  # in the order they're put in place
# predictions that differ more than this (relative) from PyTorch's: the export is refused
MAX_EXPORT_DIFF = 1e-3


def network_digest(model_dir: str | Path) -> str:
    """sha1 of the model.pt an export was made from: an export copied over with a retrained
    model's other files, but not deleted, must not load with them."""
    return _sha1(Path(model_dir) / "model.pt")


def _sha1(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _graph_digests(folder: Path) -> dict[str, str]:
    """sha1 of the graph and its weights: a graph from another model beside this network.json
    (copied over, or half written) must not load with its scaling."""
    return {name: _sha1(folder / name) for name in (ONNX_FILE, ONNX_DATA_FILE)
            if (folder / name).exists()}  # fmt: skip


def remove_export(model_dir: str | Path) -> None:
    for name in EXPORT_FILES:
        (Path(model_dir) / name).unlink(missing_ok=True)


def session_threads() -> int:
    """onnxruntime's threads per run: YTVIEWS_ONNX_THREADS, else the CPUs this process may use
    (not the host's: in a container with a CPU quota those are far more), at most 4. The API
    runs many requests at once, each with its own run."""
    raw = os.environ.get("YTVIEWS_ONNX_THREADS", "")
    if raw.strip().isdigit() and int(raw) > 0:
        return int(raw)
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = os.cpu_count() or 1
    return max(1, min(4, cpus))


def _torch_version(version: str) -> tuple[int, int]:
    major, minor = (version.split("+")[0].split(".") + ["0"])[:2]
    return int(major), int("".join(c for c in minor if c.isdigit()) or 0)


def export_onnx(model_dir: str | Path, opset: int = 18) -> Path:
    """Export a saved model's network ensemble to ONNX (needs torch and onnx)."""
    import torch

    from .predictor import Predictor, VideoInput

    if _torch_version(torch.__version__) < MIN_TORCH:
        raise ImportError(
            f"exporting to ONNX needs PyTorch {'.'.join(map(str, MIN_TORCH))} or later "
            f"(this is {torch.__version__}): pip install -U torch"
        )
    model_dir = Path(model_dir)
    p = Predictor.load(model_dir, backend="torch")
    nn_reg = getattr(p.regressor, "nn", p.regressor)
    example = p.features.transform(pd.DataFrame([VideoInput(title="example").to_row()] * 2))
    keys = sorted(example)

    class Ensemble(torch.nn.Module):
        def __init__(self, members: list[torch.nn.Module]) -> None:
            super().__init__()
            self.members = torch.nn.ModuleList(members)

        def forward(self, *tensors: torch.Tensor) -> torch.Tensor:
            x = dict(zip(keys, tensors, strict=True))
            return torch.stack([m(x) for m in self.members]).mean(0)

    model = Ensemble(nn_reg.members).eval()
    args = tuple(
        torch.tensor(example[k], dtype=torch.long if k == "category" else torch.float32)
        for k in keys
    )
    # Written next to the model, then moved in (the json last): an export stopped half way
    # leaves the old one whole, instead of a truncated graph beside a json that still matches.
    staging = model_dir / ".onnx-export"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir()
    out = staging / ONNX_FILE
    with torch.no_grad():
        batch = torch.export.Dim("batch", min=1)
        torch.onnx.export(
            model, args, str(out), input_names=keys, output_names=["quantiles"],
            dynamic_shapes=(tuple({0: batch} for _ in keys),),  # *tensors is one argument
            opset_version=opset, dynamo=True,
            verbose=False,
        )  # fmt: skip
    (staging / ONNX_META_FILE).write_text(
        json.dumps(
            {
                "inputs": keys,
                "quantiles": list(nn_reg.quantiles),
                "y_mean": float(nn_reg.y_mean),
                "y_std": float(nn_reg.y_std),
                "interval_offset": float(nn_reg.interval_offset),
                "model_sha1": network_digest(model_dir),
                "graph_sha1": _graph_digests(staging),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if not (staging / ONNX_DATA_FILE).exists():  # small graphs keep their weights inside
        (model_dir / ONNX_DATA_FILE).unlink(missing_ok=True)
    for name in EXPORT_FILES:
        if (staging / name).exists():
            os.replace(staging / name, model_dir / name)
    shutil.rmtree(staging, ignore_errors=True)
    return model_dir / ONNX_FILE


class OnnxNetwork:
    """Drop-in for :class:`~ytviews.train.NeuralRegressor` at prediction time."""

    def __init__(self, session: Any, meta: dict[str, Any]) -> None:
        self.session = session
        self.inputs = list(meta["inputs"])
        self.quantiles = tuple(meta["quantiles"])
        self.y_mean = float(meta["y_mean"])
        self.y_std = float(meta["y_std"])
        self.interval_offset = float(meta["interval_offset"])

    @classmethod
    def load(cls, model_dir: str | Path) -> OnnxNetwork:
        model_dir = Path(model_dir)
        if not (model_dir / ONNX_FILE).exists():
            raise FileNotFoundError(
                f"No ONNX export in {model_dir}; run `ytviews export-onnx {model_dir}` first "
                "(or install PyTorch)."
            )
        if not (model_dir / ONNX_META_FILE).exists():
            raise FileNotFoundError(
                f"{model_dir / ONNX_META_FILE} is missing; run `ytviews export-onnx {model_dir}` "
                "again."
            )
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - depends on the install
            raise ImportError("the ONNX backend needs `pip install onnxruntime`") from exc
        meta = json.loads((model_dir / ONNX_META_FILE).read_text(encoding="utf-8"))
        stale = FileNotFoundError(
            f"The ONNX export in {model_dir} is from an earlier version of this model; run "
            f"`ytviews export-onnx {model_dir}` again."
        )
        if meta.get("model_sha1") and meta["model_sha1"] != network_digest(model_dir):
            raise stale
        graph = meta.get("graph_sha1")
        if graph is not None and graph != _graph_digests(model_dir):
            raise stale  # another model's graph beside this json, or one half written
        if not meta.get("model_sha1") or graph is None:
            warnings.warn(f"The ONNX export in {model_dir} predates its checks, so it can't be "
                          f"verified; run `ytviews export-onnx {model_dir}` again.",
                          stacklevel=2)  # fmt: skip
        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = session_threads()
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        session = ort.InferenceSession(
            str(model_dir / ONNX_FILE), options, providers=["CPUExecutionProvider"]
        )
        return cls(session, meta)

    def predict_quantiles(self, inputs: dict[str, np.ndarray], calibrated: bool = True):
        feed = {
            k: inputs[k].astype(np.int64 if k == "category" else np.float32) for k in self.inputs
        }
        q = self.session.run(None, feed)[0].astype(np.float64) * self.y_std + self.y_mean
        if calibrated:
            m = self.quantiles.index(0.5)
            widen(q, m, self.interval_offset)
        return q

    def predict(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        return self.predict_quantiles(inputs)[:, self.quantiles.index(0.5)]
