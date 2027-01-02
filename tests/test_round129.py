"""Round 129: OCR reads thumbnails as the other encoders do (upright, on white, letterbox
cropped), keeping the old reading for models saved before; API uploads keep what each model's
decode needs; downloads check the whole image, re-fetch broken files and tell a full disk
from an unreachable server; a dark 4:3 picture is not taken for a letterboxed frame."""

import io
import urllib.request

import numpy as np
import pytest
from PIL import Image

from ytviews import images, ocr
from ytviews.collect import download_thumbnails
from ytviews.store import VideoStore


@pytest.fixture
def engine(monkeypatch, tmp_path):
    monkeypatch.setenv("YTVIEWS_CACHE_DIR", str(tmp_path / "cache"))
    seen = []

    def fake(arr):
        seen.append(arr)
        h, w = arr.shape[:2]  # one word box over the top half of what it is shown
        return [([[0, 0], [w, 0], [w, h / 2], [0, h / 2]], "hello", 0.9)], None

    monkeypatch.setattr(ocr, "_ENGINE", fake)
    ocr._FAILED_DIGESTS.clear()
    return seen


def _letterboxed(tmp_path):
    frame = Image.new("RGB", (480, 360), (0, 0, 0))
    frame.paste(Image.new("RGB", (480, 270), (180, 120, 60)), (0, 45))
    path = tmp_path / "hq.png"
    frame.save(path)
    return path


def test_ocr_reads_the_cropped_picture(tmp_path, engine):
    read = ocr.read_thumbnail(_letterboxed(tmp_path))
    assert engine[-1].shape[:2] == (270, 480)  # was 360: the bars were read too
    assert read["area"] == pytest.approx(0.5)


def test_ocr_reads_transparency_on_white(tmp_path, engine):
    path = tmp_path / "t.png"
    Image.new("RGBA", (64, 36), (0, 0, 0, 0)).save(path)
    ocr.read_thumbnail(path)
    assert engine[-1].min() == 255  # was black: black text on it vanished


def test_a_model_saved_before_keeps_its_ocr_reading(tmp_path, engine):
    enc = ocr.OcrImageEncoder.__new__(ocr.OcrImageEncoder)
    enc.base = images.ImageStatsEncoder()
    del enc.base.decode  # both as unpickled from an older version: no decode attribute
    enc.transform([str(_letterboxed(tmp_path))], ["t"])
    assert engine[-1].shape[:2] == (360, 480)  # read as it was trained


def test_the_api_keeps_transparency_and_orientation(tmp_path):
    import base64

    from ytviews.api import _decode_image

    clear = io.BytesIO()
    Image.new("RGBA", (64, 36), (0, 0, 0, 0)).save(clear, "PNG")
    with Image.open(io.BytesIO(_decode_image(base64.b64encode(clear.getvalue())))) as img:
        assert "A" in img.mode  # an old model's decode sees it as before; a new one on white
    exif = Image.Exif()
    exif[0x0112] = 6
    jpg = io.BytesIO()
    Image.new("RGB", (64, 36), (200, 10, 10)).save(jpg, "JPEG", exif=exif)
    path = tmp_path / "up.png"
    path.write_bytes(_decode_image(base64.b64encode(jpg.getvalue())))
    assert images._open(path).size == (36, 64)  # the tag survives: read upright
    assert images._open(path, 1).size == (64, 36)  # and as an old model read it


def test_a_dark_4_3_picture_is_not_cropped(tmp_path):
    night = np.full((360, 480, 3), 5, np.uint8)
    night[150:210] = 200  # a lit window in the middle; sky and ground near black
    path = tmp_path / "night.png"
    Image.fromarray(night).save(path)
    assert images._open(path).size == (480, 360)  # was cropped to 480x270


def _store(tmp_path, n=2):
    store = VideoStore(tmp_path / "d.db")
    store.upsert_videos([{"video_id": f"v{i}", "channel_id": "c", "title": "t",
                          "published_at": "2024-01-01T00:00:00Z", "views": 1,
                          "thumbnail_url": f"https://img.example/v{i}.jpg",
                          "fetched_at": "2024-02-01T00:00:00+00:00"}
                         for i in range(n)])  # fmt: skip
    return store


class _Resp:
    def __init__(self, data):
        self.data = data

    def read(self):
        return self.data

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _jpeg():
    buf = io.BytesIO()
    Image.new("RGB", (64, 36), (9, 90, 9)).save(buf, "JPEG")
    return buf.getvalue()


def test_a_truncated_download_is_not_saved(tmp_path, monkeypatch):
    data = _jpeg()
    monkeypatch.setattr(urllib.request, "urlopen", lambda u, timeout: _Resp(data[:-20]))
    with _store(tmp_path, 1) as store:
        assert download_thumbnails(store, tmp_path / "th", workers=1) == (0, 1)
    assert not (tmp_path / "th" / "v0.jpg").exists()  # was saved, and never fetched again


def test_a_broken_file_from_before_is_fetched_again(tmp_path, monkeypatch):
    folder = tmp_path / "th"
    folder.mkdir()
    (folder / "v0.jpg").write_text("<html>proxy error</html>")
    (folder / "v1.jpg").write_bytes(b"")
    monkeypatch.setattr(urllib.request, "urlopen", lambda u, timeout: _Resp(_jpeg()))
    with _store(tmp_path) as store:
        assert download_thumbnails(store, folder, workers=1) == (2, 0)  # was (0, 0)


def test_a_full_disk_is_not_an_unreachable_server(tmp_path, monkeypatch, caplog):
    from pathlib import Path

    monkeypatch.setattr(urllib.request, "urlopen", lambda u, timeout: _Resp(_jpeg()))

    def full(self, data):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Path, "write_bytes", full)
    with _store(tmp_path, 10) as store:
        assert download_thumbnails(store, tmp_path / "th", workers=1) == (0, 10)  # was raised
    assert "could not be saved" in caplog.text and "No space" in caplog.text
