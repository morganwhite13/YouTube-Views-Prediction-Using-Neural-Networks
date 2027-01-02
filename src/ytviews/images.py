"""Thumbnail encoders: turn thumbnail images into fixed-size vectors.

* ``clip``  - CLIP image embeddings (``clip-ViT-B-32`` via sentence-transformers), which capture
  *what* is in the thumbnail (faces, text, objects, style).
* ``stats`` - hand-crafted, fully offline image statistics: brightness, contrast, saturation,
  colourfulness, edge density, a coarse luminance layout and a hue histogram. These are the
  properties thumbnail-design advice usually talks about ("bright, high-contrast, saturated").
* ``stats+faces`` - the same plus face count, the largest face's size and its position (needs
  ``pip install 'ytviews[faces]'``).

Every encoder returns ``(features, missing)``: rows whose image is absent or unreadable get zero
features and ``missing=True``, so a model can be used with or without a thumbnail.
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

DEFAULT_CLIP_MODEL = "clip-ViT-B-32"
_SIZE = (64, 36)  # 16:9, small enough to be fast, large enough for layout/colour statistics
_MODEL_CACHE: dict[str, Any] = {}


def thumbnail_dir_for(db_path: str | Path) -> Path:
    """Folder where thumbnails for a given database live (``data/ytviews_thumbnails/``)."""
    db_path = Path(db_path)
    return db_path.parent / f"{db_path.stem}_thumbnails"


# How a thumbnail file becomes the RGB image the encoders see. 1: Pillow's plain convert.
# 2: upright (EXIF), 16-bit and float images scaled to 8 bits, transparency on white, a 4:3
# frame letterboxing a 16:9 picture (YouTube's "high" thumbnail, which training uses) cropped
# to the picture as a draft is, and images too small to read rejected. Encoders record the
# version they were fitted with: a model saved before keeps reading images as it was trained.
DECODE_VERSION = 2
MIN_SIDE = 8  # pixels: a tracking pixel or a broken download is no thumbnail
# YouTube's 4:3 thumbnail sizes (default, hqdefault, sddefault): only these are letterboxed
YOUTUBE_FRAMES = {(120, 90), (480, 360), (640, 480)}


# Uploaded thumbnails (the API, the web app) are checked before anything is decoded.
MAX_UPLOAD_BYTES = 2_000_000
# A small, highly compressible PNG can declare an enormous image that is only decoded
# later; YouTube thumbnails are at most 1280x720, so anything far beyond that is refused.
MAX_UPLOAD_PIXELS = 4096 * 4096
UPLOAD_FORMATS = ("JPEG", "PNG", "WEBP")
# the clean PNG of a noisy 4096x4096 upload is ~50 MB, written to a temp file: refused past
# this (a real thumbnail, at most 1280x720, is a few MB)
MAX_CLEAN_BYTES = 16_000_000
_PNG_MODES = {"1", "L", "LA", "I", "I;16", "P", "RGB", "RGBA"}  # what PNG stores as is


class UploadError(ValueError):
    """An uploaded thumbnail that is refused. ``kind``: too_big, too_many_pixels,
    not_an_image, unreadable or too_small (an HTTP status each, in the API)."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


def clean_upload(data: bytes) -> bytes:
    """An uploaded image as a clean PNG of the same pixels, or :class:`UploadError`.

    Only JPEG, PNG and WebP are opened (Pillow would otherwise also open EPS, decoded by
    Ghostscript if installed, PSD, TIFF and others), the size is checked from the header
    before anything is decoded, and the whole image is decoded now (``verify()`` checks
    almost nothing in a JPEG). Transparency, bit depth and the orientation tag are kept:
    each model's encoder reads the image as it was trained to (:data:`DECODE_VERSION`).
    """
    import io

    from PIL import Image

    if len(data) > MAX_UPLOAD_BYTES:
        raise UploadError("too_big", "thumbnail is larger than 2 MB")
    try:
        img = Image.open(io.BytesIO(data), formats=UPLOAD_FORMATS)
    except Exception as exc:  # noqa: BLE001 - any decoder error means "not an image"
        raise UploadError("not_an_image", "not a readable JPEG, PNG or WebP image") from exc
    with img:
        width, height = img.size
        if width * height > MAX_UPLOAD_PIXELS:
            raise UploadError(
                "too_many_pixels", f"thumbnail is {width}x{height}; at most 4096x4096 is accepted"
            )
        try:
            img.load()
            exif = img.getexif()
            if img.mode not in _PNG_MODES:  # CMYK, YCbCr...: no PNG form
                img = img.convert("RGBA" if "A" in img.mode else "RGB")
            out = io.BytesIO()
            img.save(out, format="PNG", exif=exif)
        except Exception as exc:  # noqa: BLE001
            raise UploadError("unreadable", "not a readable image") from exc
    if min(width, height) < MIN_SIDE:
        raise UploadError("too_small", "too small to be a thumbnail")
    if out.tell() > MAX_CLEAN_BYTES:
        raise UploadError("too_big", f"thumbnail is {width}x{height} of detail that doesn't "
                          "compress; send one at most 1280x720")  # fmt: skip
    return out.getvalue()


def _normalise(img):
    """Decode version 2 of an open PIL image (see :data:`DECODE_VERSION`), or None."""
    from PIL import Image, ImageOps

    img = ImageOps.exif_transpose(img)
    if img.mode in ("I", "F") or img.mode.startswith("I;16"):
        a = np.asarray(img, dtype=np.float64)
        top = a.max() if a.size else 0.0
        # floats in 0..1, else 16-bit counts: Pillow's convert clips them to 0 or 255
        scale = 255.0 if img.mode == "F" and top <= 1.0 else (255.0 / 65535.0 if top > 255 else 1)
        img = Image.fromarray(np.clip(a * scale, 0, 255).astype(np.uint8), "L")
    if img.mode in ("RGBA", "LA", "PA", "La", "RGBa") or (
        img.mode == "P" and "transparency" in img.info
    ):
        rgba = img.convert("RGBA")
        img = Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba)
    img = img.convert("RGB")
    w, h = img.size
    if min(w, h) < MIN_SIDE:
        return None
    if (w, h) in YOUTUBE_FRAMES:
        band = h // 8
        lum = np.asarray(img.convert("L"), dtype=np.float32)
        bars = np.concatenate([lum[:band], lum[-band:]])
        edge = max(2, band // 8)  # the picture's first rows just inside the bars
        inside = np.concatenate([lum[band : band + edge], lum[h - band - edge : h - band]])
        # black bars with a visible edge: a dark 4:3 picture (night sky, dark floor) has
        # no edge where the bars would end, and is left whole
        if bars.mean() < 16 and bars.std() < 8 and inside.mean() > bars.mean() + 16:
            img = img.crop((0, band, w, h - band))
    return img


def _open(path: Any, decode: int = DECODE_VERSION):
    from PIL import Image

    from .cache import no_path

    if no_path(path):
        return None
    try:
        with Image.open(path) as img:
            return _normalise(img) if decode >= 2 else img.convert("RGB")
    # DecompressionBombError (over twice Pillow's pixel limit) is not an OSError: without it,
    # one huge thumbnail stopped a whole training run instead of counting as unreadable
    # a corrupt PNG chunk raises SyntaxError, some truncated files EOFError
    # anything else a malformed file raises in a decoder or EXIF parsing (struct.error,
    # IndexError, KeyError, ZeroDivisionError...) is an unreadable image too
    except (MemoryError, RecursionError):
        raise
    except Exception:  # noqa: BLE001
        return None


def _open_hashed(item: tuple[Any, str], decode: int = DECODE_VERSION):
    """``(path, key)``: the image decoded from the very bytes ``key`` hashes, or None (as
    :func:`_open`) when the file can't be read or has changed since it was hashed, so
    features are never cached under another file's key."""
    import hashlib
    import io

    path, key = item
    try:
        data = Path(path).read_bytes()
    except (OSError, ValueError, TypeError):
        return None
    if hashlib.sha1(data).hexdigest() != key:
        return None  # replaced mid-run: NaN now (not cached), encoded afresh next time
    return _open(io.BytesIO(data), decode)


# A training run transforms the same thumbnails many times (splits, augmented copies, the blend
# choice, the refit, every tuning trial): decoding each again was over 40% of a training run.
# Statistics are remembered per file, keyed by path, modification time and size, so an edited
# or replaced file is read again.
_STATS_MEMO: dict[tuple, np.ndarray | None] = {}
_STATS_MEMO_MAX = 200_000


def _cached_stats(path: Any, decode: int = DECODE_VERSION) -> np.ndarray | None:
    """:func:`image_stats` of the image at ``path`` (None if unreadable), remembered."""
    from .cache import in_request, no_path

    if no_path(path):
        return None
    try:
        st = os.stat(path)
    except (OSError, ValueError, TypeError):
        return None
    key = (str(path), st.st_mtime_ns, st.st_size, decode)
    try:
        return _STATS_MEMO[key]
    except KeyError:
        pass
    img = _open(path, decode)
    stats = None if img is None else image_stats(img)
    # a failure isn't remembered: it may pass (too many open files under load), and a file
    # that stays unreadable is cheap to try again
    if in_request() or stats is None:  # an upload's temporary file: never asked for again
        return stats
    if len(_STATS_MEMO) >= _STATS_MEMO_MAX:
        _STATS_MEMO.clear()
    _STATS_MEMO[key] = stats
    return stats  # not re-read from the memo: another API thread may clear it meanwhile


def image_stats(img) -> np.ndarray:
    """~40 interpretable statistics of an RGB PIL image."""
    from PIL import Image

    rgb = np.asarray(img.resize(_SIZE, Image.BILINEAR), dtype=np.float32) / 255.0
    hsv = np.asarray(img.resize(_SIZE, Image.BILINEAR).convert("HSV"), dtype=np.float32) / 255.0
    lum = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    rg, yb = r - g, 0.5 * (r + g) - b
    colourfulness = np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(
        rg.mean() ** 2 + yb.mean() ** 2
    )
    gy, gx = np.gradient(lum)
    edges = np.hypot(gx, gy)
    h, w = lum.shape
    centre = lum[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
    grid = lum.reshape(4, h // 4, 4, w // 4).mean(axis=(1, 3)).ravel()
    hue_hist = np.histogram(hsv[..., 0], bins=8, range=(0, 1), weights=hsv[..., 1])[0]
    hue_hist = hue_hist / (hue_hist.sum() + 1e-6)
    return np.concatenate(
        [
            rgb.mean(axis=(0, 1)),
            rgb.std(axis=(0, 1)),
            [
                lum.mean(),
                lum.std(),  # contrast
                np.percentile(lum, 95) - np.percentile(lum, 5),
                hsv[..., 1].mean(),  # saturation
                hsv[..., 2].mean(),
                colourfulness,
                edges.mean(),  # busy vs clean
                (edges > 0.1).mean(),
                centre.mean() - lum.mean(),  # bright subject in the middle?
                (lum > 0.9).mean(),  # blown-out highlights / white text
                (lum < 0.1).mean(),
            ],
            grid,
            hue_hist,
        ]
    ).astype(np.float32)


STATS_DIM = 3 + 3 + 11 + 16 + 8
FACE_DIM = 4
FACE_CACHE_NAMESPACE = "faces-haar-v1"
_FACES_OK: bool | None = None
_LOCAL = threading.local()  # OpenCV detectors are not safe to share between threads


def _cascade_path() -> str:
    import cv2

    return cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


def faces_available() -> bool:
    """Whether OpenCV with its bundled face detector is installed and loads."""
    global _FACES_OK
    if _FACES_OK is None:
        try:
            import cv2

            _FACES_OK = not cv2.CascadeClassifier(_cascade_path()).empty()
        except Exception:  # noqa: BLE001 - missing module, no cv2.data, OpenCV 5, ...
            _FACES_OK = False
    return _FACES_OK


def _detector():
    if getattr(_LOCAL, "detector", None) is None:
        import cv2

        _LOCAL.detector = cv2.CascadeClassifier(_cascade_path())
    return _LOCAL.detector


def face_stats(img) -> np.ndarray:
    """Faces in a thumbnail: count (capped at 3), largest face's share of the frame and its
    centre (x, y in 0..1; 0.5 when there is no face). Uses OpenCV's bundled detector."""
    import cv2

    rgb = np.asarray(img)
    # by the longer side: a 256 x 65536 upload scaled by its width alone was scanned whole
    scale = 320 / max(rgb.shape[0], rgb.shape[1], 1)
    if scale < 1:
        rgb = cv2.resize(rgb, (max(1, int(rgb.shape[1] * scale)),
                               max(1, int(rgb.shape[0] * scale))))  # fmt: skip
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    side = max(12, int(min(gray.shape) * 0.08))
    found = _detector().detectMultiScale(gray, 1.1, 5, minSize=(side, side))
    if len(found) == 0:
        return np.array([0.0, 0.0, 0.5, 0.5], dtype=np.float32)
    x, y, w, h = max(found, key=lambda f: f[2] * f[3])
    area = w * h / (gray.shape[0] * gray.shape[1])
    cx, cy = (x + w / 2) / gray.shape[1], (y + h / 2) / gray.shape[0]
    return np.array([min(len(found), 3), area, cx, cy], dtype=np.float32)


class ImageStatsEncoder:
    """Offline image statistics; with ``faces=True`` also face count, size and position.

    Face features are an explicit choice (``--image-encoder stats+faces``) and are recorded in
    ``kind``, so a model's inputs never depend on what happened to be installed.
    """

    def __init__(self, faces: bool = False) -> None:
        if faces and not faces_available():
            raise RuntimeError(
                "face features need OpenCV 4.x with its bundled face detector: "
                "pip install 'ytviews[faces]'"
            )
        self.faces = faces
        self.decode = DECODE_VERSION  # models saved before this have none: version 1

    @property
    def kind(self) -> str:
        return "stats+faces" if getattr(self, "faces", False) else "stats"

    @property
    def output_dim(self) -> int:
        return STATS_DIM + (FACE_DIM if getattr(self, "faces", False) else 0)

    def fit(self, paths: Sequence[Any]) -> ImageStatsEncoder:
        return self

    def transform(self, paths: Sequence[Any]) -> tuple[np.ndarray, np.ndarray]:
        out = np.zeros((len(paths), self.output_dim), dtype=np.float32)
        missing = np.ones(len(paths), dtype=bool)
        present: list[int] = []
        decode = getattr(self, "decode", 1)
        for i, p in enumerate(paths):
            stats = _cached_stats(p, decode)
            if stats is not None:
                out[i, :STATS_DIM] = stats
                missing[i] = False
                present.append(i)
        if getattr(self, "faces", False) and present:
            if not faces_available():
                raise RuntimeError(
                    "this model uses thumbnail face features; install them with "
                    "`pip install 'ytviews[faces]'`"
                )
            from .cache import cached_encode, file_key

            # A file that vanished since its statistics were remembered (re-downloaded mid-run)
            # has no key: count it as missing rather than caching faces under a made-up key.
            keys = {i: file_key(paths[i]) for i in present}
            gone = [i for i, k in keys.items() if k is None]
            out[gone] = 0.0
            missing[gone] = True
            present = [i for i in present if keys[i] is not None]

            def encode(batch: list[Any]) -> np.ndarray:
                # an image that can't be decoded now (replaced by a truncated download since
                # its statistics were read) is NaN, as in CLIP: never cached as "no faces"
                # one image decoded at a time: a cold cache is the whole dataset
                return np.stack([
                    face_stats(img) if img is not None else np.full(FACE_DIM, np.nan, np.float32)
                    for img in (_open_hashed(item, decode) for item in batch)
                ])  # fmt: skip

            if present:
                faces = cached_encode(
                    _namespace(FACE_CACHE_NAMESPACE, decode), [keys[i] for i in present],
                    [(paths[i], keys[i]) for i in present], encode, FACE_DIM,
                )  # fmt: skip
                bad = ~np.isfinite(faces).all(axis=1)
                faces[bad] = 0.0
                out[present, STATS_DIM:] = faces
                unreadable = [i for i, b in zip(present, bad, strict=True) if b]
                out[unreadable] = 0.0
                missing[unreadable] = True
        return out, missing


CLIP_CHUNK = 64  # thumbnails decoded and encoded at a time


def _namespace(name: str, decode: int) -> str:
    """The embedding-cache namespace: vectors of images decoded another way are another
    model's (version 1 keeps the names caches already have)."""
    return name if decode < 2 else f"{name}@decode{decode}"


class ClipImageEncoder:
    kind = "clip"

    def __init__(self, model_name: str = DEFAULT_CLIP_MODEL) -> None:
        self.model_name = model_name
        self._dim: int | None = None
        self.decode = DECODE_VERSION  # models saved before this have none: version 1

    def _model(self) -> Any:
        if self.model_name not in _MODEL_CACHE:
            from sentence_transformers import SentenceTransformer

            _MODEL_CACHE[self.model_name] = SentenceTransformer(self.model_name, device="cpu")
        return _MODEL_CACHE[self.model_name]

    @property
    def output_dim(self) -> int:
        if self._dim is None:
            model = self._model()
            dim = model.get_sentence_embedding_dimension()
            if dim is None:  # CLIP models don't report it in some sentence-transformers versions
                from PIL import Image

                blank = Image.new("RGB", (32, 32))
                dim = np.asarray(model.encode([blank], show_progress_bar=False)).shape[-1]
            self._dim = int(dim)
        return self._dim

    def fit(self, paths: Sequence[Any]) -> ClipImageEncoder:
        _ = self.output_dim
        return self

    def transform(self, paths: Sequence[Any]) -> tuple[np.ndarray, np.ndarray]:
        from .cache import cached_encode, file_key

        out = np.zeros((len(paths), self.output_dim), dtype=np.float32)
        missing = np.ones(len(paths), dtype=bool)
        # Hash first: cached thumbnails are never decoded at all.
        keys = [file_key(p) for p in paths]
        idx = [i for i, k in enumerate(keys) if k is not None]

        decode = getattr(self, "decode", 1)

        def embed(images: list[Any]) -> np.ndarray:
            from .text import ENCODE_LOCK  # shared models, one thread at a time (see there)

            with ENCODE_LOCK:
                return np.asarray(self._model().encode(
                    images, batch_size=32, normalize_embeddings=True, show_progress_bar=False,
                ))  # fmt: skip

        def encode(batch: list[Any]) -> np.ndarray:
            rows = np.full((len(batch), self.output_dim), np.nan, dtype=np.float32)
            # in chunks: a cold cache is every thumbnail, too many to hold decoded at once
            for start in range(0, len(batch), CLIP_CHUNK):
                images = [_open_hashed(item, decode) for item in batch[start : start + CLIP_CHUNK]]
                ok = [j for j, img in enumerate(images) if img is not None]  # NaN = unreadable
                if not ok:
                    continue
                try:
                    rows[[start + j for j in ok]] = embed([images[j] for j in ok])
                except Exception:  # noqa: BLE001 - one odd image: find it, the rest still count
                    for j in ok:
                        try:
                            rows[start + j] = embed([images[j]])[0]
                        except Exception as exc:  # noqa: BLE001
                            log.warning("CLIP could not encode a thumbnail (%s)", exc)
            return rows

        if idx:
            emb = cached_encode(
                _namespace(self.model_name, decode), [keys[i] for i in idx],
                [(paths[i], keys[i]) for i in idx], encode, self.output_dim,
            )  # fmt: skip
            good = np.isfinite(emb).all(axis=1)
            rows = np.asarray(idx)
            out[rows[good]] = emb[good]
            missing[rows[good]] = False
        return out, missing


def make_image_encoder(kind: str = "auto", model_name: str = DEFAULT_CLIP_MODEL):
    """``auto`` prefers CLIP, then image statistics with face features if OpenCV is installed,
    then plain image statistics. The choice is recorded in the encoder's ``kind``. Append
    ``+ocr`` (``stats+ocr``, ``clip+ocr``) to add thumbnail-text features (:mod:`ytviews.ocr`)."""
    if kind.endswith("+ocr"):
        from .ocr import OcrImageEncoder

        return OcrImageEncoder(make_image_encoder(kind[: -len("+ocr")] or "auto", model_name))
    if kind == "stats":
        return ImageStatsEncoder()
    if kind == "stats+faces":
        return ImageStatsEncoder(faces=True)
    if kind in ("clip", "auto"):
        try:
            return ClipImageEncoder(model_name).fit([])
        except Exception as exc:
            if kind == "clip":
                raise
            fallback = ImageStatsEncoder(faces=faces_available())
            log.warning("CLIP unavailable (%s); using offline %s", exc, fallback.kind)
            return fallback
    raise ValueError(
        f"unknown image encoder {kind!r}; expected auto, clip, stats or stats+faces (+ocr)"
    )


def attach_thumbnails(df, directory: str | Path):
    """Add a ``thumbnail_path`` column pointing at ``<directory>/<video_id>.jpg`` when present."""
    directory = Path(directory)
    df = df.copy()
    paths = [directory / f"{vid}.jpg" for vid in df["video_id"]]
    df["thumbnail_path"] = [str(p) if p.exists() else None for p in paths]
    return df
