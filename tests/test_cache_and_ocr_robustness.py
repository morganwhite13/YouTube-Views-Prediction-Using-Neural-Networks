"""The embedding cache and OCR degrade gracefully instead of failing a whole run."""

import numpy as np
from PIL import Image

from ytviews import ocr
from ytviews.cache import EmbeddingCache, cached_encode


def _image(path):
    Image.new("RGB", (64, 36), (30, 30, 60)).save(path)
    return str(path)


def test_ocr_respects_ytviews_cache_off(tmp_path, monkeypatch):
    monkeypatch.setenv("YTVIEWS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("YTVIEWS_CACHE", "0")
    calls = []
    monkeypatch.setattr(ocr, "_engine", lambda: lambda img: calls.append(1) or ([], None))
    path = _image(tmp_path / "a.jpg")
    assert ocr.read_thumbnail(path) == {"text": "", "area": 0.0}
    assert ocr.read_thumbnail(path) is not None
    assert len(calls) == 2  # read twice: nothing cached
    assert not (tmp_path / "cache" / "ocr").exists()


def test_one_image_the_ocr_engine_chokes_on_is_skipped(tmp_path, monkeypatch):
    monkeypatch.setenv("YTVIEWS_CACHE_DIR", str(tmp_path / "cache"))

    def engine(img):
        raise RuntimeError("onnxruntime: invalid input shape")

    monkeypatch.setattr(ocr, "_engine", lambda: engine)
    out = ocr.ocr_features([_image(tmp_path / "a.jpg")], ["title"])
    assert out.shape == (1, ocr.OCR_DIM) and not out.any()  # a missing row, not a crash


def test_a_cached_vector_of_another_length_is_re_encoded(tmp_path, monkeypatch):
    monkeypatch.setenv("YTVIEWS_CACHE_DIR", str(tmp_path / "cache"))
    with EmbeddingCache("model") as c:
        c.put_many({"k": np.ones(3, dtype=np.float32)})  # written when the model gave 3 values
    out = cached_encode("model", ["k"], ["item"], lambda batch: np.full((len(batch), 5), 2.0), 5)
    assert out.shape == (1, 5) and (out == 2.0).all()
