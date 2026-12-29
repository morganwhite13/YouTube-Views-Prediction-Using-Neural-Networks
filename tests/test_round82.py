"""Round 82: features are cached only under the bytes they came from; OCR failures are unknown."""

import hashlib

import numpy as np
import pytest

from ytviews import cache, images


def _png(path, colour):
    from PIL import Image

    Image.new("RGB", (64, 36), colour).save(path)
    return hashlib.sha1(path.read_bytes()).hexdigest()


def test_an_image_replaced_after_hashing_is_not_decoded_under_the_old_hash(tmp_path):
    p = tmp_path / "t.png"
    old = _png(p, (200, 0, 0))
    assert images._open_hashed((p, old)) is not None
    _png(p, (0, 0, 200))  # re-downloaded mid-run
    assert images._open_hashed((p, old)) is None


def test_face_features_of_a_replaced_file_are_not_cached_under_its_old_hash(tmp_path, monkeypatch):
    if not images.faces_available():
        pytest.skip("needs OpenCV's face detector")
    monkeypatch.setenv("YTVIEWS_CACHE_DIR", str(tmp_path / "cache"))
    p = tmp_path / "t.png"
    old = _png(p, (200, 0, 0))
    real = cache.file_key

    def key_then_replace(path):
        key = real(path)
        _png(p, (0, 0, 200))  # the file changes between hashing and decoding
        return key

    monkeypatch.setattr(cache, "file_key", key_then_replace)
    enc = images.ImageStatsEncoder(faces=True)
    enc.transform([str(p)])
    with cache.EmbeddingCache(images.FACE_CACHE_NAMESPACE) as c:
        assert old not in c.get_many([old])  # was: the new image's faces stored as the old one's


def test_an_ocr_failure_is_unknown_not_no_text(tmp_path, monkeypatch):
    pytest.importorskip("rapidocr_onnxruntime")
    from ytviews import ocr

    monkeypatch.setenv("YTVIEWS_CACHE_DIR", str(tmp_path / "cache"))
    p = tmp_path / "t.png"
    _png(p, (10, 120, 30))
    calls = []

    def broken(arr):
        calls.append(1)
        raise RuntimeError("odd image")

    monkeypatch.setattr(ocr, "_engine", lambda: broken)
    monkeypatch.setattr(ocr, "_FAILED_DIGESTS", set(), raising=False)
    enc = ocr.OcrImageEncoder.__new__(ocr.OcrImageEncoder)
    enc.base = images.ImageStatsEncoder(faces=False)
    _, missing = enc.transform([str(p), str(p), str(p)], ["x"] * 3)
    assert missing.all()  # was: read as a thumbnail with no text
    assert len(calls) == 1  # one try per image per run, not one per row
    assert np.isfinite(_).all()
