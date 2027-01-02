"""Round 162: caches, images and the ONNX export. A cache row that isn't whole float32s is
a miss, not a crash; any decode error is an unreadable image; face detection scales a very
tall image down; every ONNX export is checked against PyTorch, thumbnails included."""

import shutil
import sqlite3
import struct

import numpy as np
import pytest
from PIL import Image

import ytviews.images as images
from ytviews.cache import EmbeddingCache


def test_a_torn_cache_row_is_a_miss(tmp_path):
    cache = EmbeddingCache("ns", tmp_path)
    cache.put_many({"good": np.ones(4, np.float32)})
    with sqlite3.connect(tmp_path / "embeddings.sqlite") as conn:
        conn.execute("INSERT OR REPLACE INTO emb VALUES ('ns', 'torn', ?)", (b"\x00" * 7,))
    got = cache.get_many(["good", "torn"])  # was: ValueError from np.frombuffer
    assert list(got) == ["good"]


def test_any_decode_error_is_an_unreadable_image(tmp_path, monkeypatch):
    path = tmp_path / "a.jpg"
    Image.new("RGB", (32, 18)).save(path)

    def bad_exif(img):
        raise struct.error("bad EXIF offset")

    monkeypatch.setattr(images, "_normalise", bad_exif)
    assert images._open(path) is None  # was: struct.error stopped the run


def test_face_detection_scales_a_tall_image_down(monkeypatch):
    pytest.importorskip("cv2")
    shapes = []

    class Detector:  # some OpenCV builds have no cascade detector: only the scaling is tested
        def detectMultiScale(self, gray, *a, **k):  # noqa: N802 - OpenCV's name
            shapes.append(gray.shape)
            return []

    monkeypatch.setattr(images, "_detector", Detector)
    images.face_stats(Image.new("RGB", (256, 8000)))
    assert max(shapes[0]) <= 320  # was: 256 x 8000, scanned whole


def test_every_onnx_export_is_checked_with_a_thumbnail(trained, tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    import ytviews.onnx_backend as ob
    from ytviews.predictor import Predictor

    model = tmp_path / "model"
    shutil.copytree(trained[0], model)
    seen = []
    real = Predictor.predict

    def spy(self, videos, *a, **k):
        seen.extend(v.thumbnail_path for v in videos)
        return real(self, videos, *a, **k)

    monkeypatch.setattr(Predictor, "predict", spy)
    ob.export_onnx(model)  # as `update` re-exports: was never compared with PyTorch
    assert seen, "the export wasn't checked"
    if Predictor.load(model).features.uses_thumbnails:
        assert any(seen)
    monkeypatch.setattr(ob, "MAX_EXPORT_DIFF", -1.0)  # any difference is too much
    with pytest.raises(ValueError, match="removed"):
        ob.export_onnx(model)
    assert not (model / ob.ONNX_FILE).exists()
