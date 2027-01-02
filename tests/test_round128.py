"""Round 128: thumbnails are read upright, 16-bit and transparent images correctly, YouTube's
letterboxed 4:3 frame as the 16:9 picture, tiny images as missing; models saved before keep
the old reading; one odd image doesn't stop a CLIP batch."""

import numpy as np
from PIL import Image

from ytviews import images


def _save(tmp_path, img, name, **kw):
    path = tmp_path / name
    img.save(path, **kw)
    return str(path)


def test_a_16_bit_image_is_scaled_not_clipped(tmp_path):
    a = np.tile(np.linspace(0, 65535, 64, dtype=np.uint16), (36, 1))
    img = images._open(_save(tmp_path, Image.fromarray(a), "g.png"))
    assert 100 < np.asarray(img).mean() < 155  # was 99.6% at 255


def test_transparency_is_on_white(tmp_path):
    clear = Image.new("RGBA", (64, 36), (0, 0, 0, 0))
    img = images._open(_save(tmp_path, clear, "t.png"))
    assert np.asarray(img).min() == 255  # was black


def test_exif_orientation_is_applied(tmp_path):
    wide = Image.new("RGB", (64, 36), (200, 10, 10))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees to display
    path = _save(tmp_path, wide, "r.jpg", exif=exif)
    assert images._open(path).size == (36, 64)  # was (64, 36): sideways


def test_youtubes_letterboxed_frame_is_cropped_to_the_picture(tmp_path):
    frame = Image.new("RGB", (480, 360), (0, 0, 0))
    frame.paste(Image.new("RGB", (480, 270), (180, 120, 60)), (0, 45))
    img = images._open(_save(tmp_path, frame, "hq.png"))
    assert img.size == (480, 270)
    plain = Image.new("RGB", (480, 270), (180, 120, 60))
    a = images.image_stats(img)
    b = images.image_stats(images._open(_save(tmp_path, plain, "draft.png")))
    assert np.allclose(a, b, atol=1e-3)  # a stored thumbnail now reads as the draft does


def test_a_tiny_image_is_missing(tmp_path):
    out, missing = images.ImageStatsEncoder().transform(
        [_save(tmp_path, Image.new("RGB", (1, 1)), "px.png")]
    )
    assert missing[0]  # was a "thumbnail" of one pixel


def test_a_model_saved_before_reads_images_as_it_was_trained(tmp_path):
    enc = images.ImageStatsEncoder()
    del enc.decode  # as unpickled from an older version
    clear = _save(tmp_path, Image.new("RGBA", (64, 36), (0, 0, 0, 0)), "t.png")
    out, _ = enc.transform([clear])
    assert out[0, :3].max() == 0  # still black, as when it was trained


def test_one_odd_image_does_not_stop_a_clip_batch(tmp_path, monkeypatch):
    monkeypatch.setenv("YTVIEWS_CACHE_DIR", str(tmp_path / "cache"))

    class Fake:
        def encode(self, imgs, **kw):
            if any(i.size == (64, 37) for i in imgs):
                raise ValueError("Unable to infer channel dimension format")
            return np.ones((len(imgs), 4))

    enc = images.ClipImageEncoder("fake-r128")
    enc._dim = 4
    monkeypatch.setattr(enc, "_model", lambda: Fake())
    ok = _save(tmp_path, Image.new("RGB", (64, 36), (9, 9, 9)), "a.png")
    odd = _save(tmp_path, Image.new("RGB", (64, 37), (9, 9, 9)), "b.png")
    out, missing = enc.transform([ok, odd])
    assert list(missing) == [False, True]  # was: the whole transform raised
