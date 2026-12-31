"""Round 118: OCR treats decoder errors as unreadable, reads each file once per batch, keeps
no failures inside a request; a retrain of an "auto" model asks for "auto" again."""

from types import SimpleNamespace

import pytest
from PIL import Image

from ytviews import ocr
from ytviews.cli import _retrain_text_encoder


class _Engine:
    def __init__(self, fail=False):
        self.calls, self.fail = 0, fail

    def __call__(self, arr):
        self.calls += 1
        if self.fail:
            raise RuntimeError("out of memory")
        return [], None


@pytest.fixture
def engine(monkeypatch, tmp_path):
    e = _Engine()
    monkeypatch.setattr(ocr, "_engine", lambda: e)
    ocr._FAILED_DIGESTS.clear()
    path = tmp_path / "t.jpg"
    Image.new("RGB", (64, 36)).save(path)
    return e, str(path)


def test_a_decoder_error_is_unreadable(engine, monkeypatch):
    _, path = engine

    class Broken:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def convert(self, mode):
            raise SyntaxError("broken PNG file")

        def __getattr__(self, name):  # load, getexif...: OCR decodes as images do (round 129)
            raise SyntaxError("broken PNG file")

    monkeypatch.setattr(Image, "open", lambda f: Broken())
    assert ocr.read_thumbnail(path) is None  # was raised, stopping training


def test_each_file_is_read_once_per_batch(engine):
    from ytviews.cache import request

    e, path = engine
    with request():  # an API request: no disk cache to fall back on
        ocr.ocr_features([path] * 168, ["x"] * 168)  # a publish-time grid
    assert e.calls == 1  # was 168 OCR passes


def test_a_failure_inside_a_request_is_not_kept(engine):
    from ytviews.cache import request

    e, path = engine
    e.fail = True
    with request():
        assert ocr.read_thumbnail(path) is ocr.FAILED
    e.fail = False
    with request():
        assert ocr.read_thumbnail(path) is not ocr.FAILED  # was FAILED until restart


def test_an_auto_model_retrains_with_auto():
    fell_back = SimpleNamespace(features=SimpleNamespace(encoder_kind="tfidf"))
    assert _retrain_text_encoder({"requested": {"text_encoder": "auto"}}, fell_back) == "auto"
    chosen = SimpleNamespace(features=SimpleNamespace(encoder_kind="sbert-multi"))
    assert _retrain_text_encoder({"requested": {"text_encoder": "sbert"}}, chosen) == "sbert-multi"
