"""Text on thumbnails (OCR), as extra thumbnail features.

``--image-encoder stats+ocr`` (or ``clip+ocr``) reads the words on each thumbnail with RapidOCR
(``pip install 'ytviews[ocr]'``; its models ship inside the package, so it works offline) and
adds four columns to the thumbnail inputs:

* ``log1p(words)``: how many words the thumbnail shows,
* ``text_area``: the share of the image covered by text boxes,
* ``has_text``: whether there is any readable text at all,
* ``title_overlap``: the share of the thumbnail's words that are also in the title (a thumbnail
  that just repeats the title is common advice to avoid; the model learns whether it matters).

Reading text is slow (about half a second a thumbnail), so results are cached on disk by file
content under the embedding cache (``$YTVIEWS_CACHE_DIR/ocr``).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .cache import cache_dir, enabled, in_request, no_path

log = logging.getLogger(__name__)

OCR_DIM = 4  # log1p(words), text area, has text, title overlap
MAX_WIDTH = 640  # thumbnails are read at this width: plenty for thumbnail-sized lettering
MIN_CONFIDENCE = 0.5
# any script's letters and digits: "été" and "日本語" are words, not nothing
_WORD_RE = re.compile(r"[\w']+")
# bumped when the settings or the engine change, so old cached readings aren't reused
CACHE_VERSION = f"v2-w{MAX_WIDTH}-c{MIN_CONFIDENCE}"
_ENGINE: Any = None


def ocr_available() -> bool:
    try:
        import rapidocr_onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


def _engine() -> Any:
    global _ENGINE
    if _ENGINE is None:
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError as exc:
            raise ImportError(
                "thumbnail text features need RapidOCR: pip install 'ytviews[ocr]'"
            ) from exc
        _ENGINE = RapidOCR()
    return _ENGINE


def words(text: str) -> list[str]:
    return [w for w in _WORD_RE.findall(text.casefold()) if w.strip("_'")]


FAILED = {"failed": True}  # the engine failed on a readable image: unknown, not "no text"
_FAILED_DIGESTS: set[tuple[str, int]] = (
    set()
)  # this run's failures, not retried (nor logged) per row


def read_thumbnail(path: str | Path, decode: int | None = None) -> dict[str, Any] | None:
    """``{"text", "area"}`` for an image file (cached by content), None if unreadable, or
    :data:`FAILED` when OCR itself failed on it. ``decode`` is how the image is read
    (:data:`ytviews.images.DECODE_VERSION`, the default): the pixels the other thumbnail
    features see, so a text box's area is a share of the same picture."""
    from .images import DECODE_VERSION, _normalise

    decode = DECODE_VERSION if decode is None else decode
    if no_path(path):
        return None
    try:
        data = Path(path).read_bytes()
    except (OSError, TypeError, ValueError):
        return None
    digest = hashlib.sha1(data).hexdigest()
    # a request keeps nothing between calls (cache.request): a failure under load would
    # otherwise stick to that upload for the life of the server
    remember = not in_request()
    if remember and (digest, decode) in _FAILED_DIGESTS:
        return FAILED
    # readings of images decoded another way are another reading (version 1: the old folder)
    version = CACHE_VERSION if decode < 2 else f"{CACHE_VERSION}-d{decode}"
    cache = cache_dir() / "ocr" / version / f"{digest}.json" if enabled() else None
    if cache is not None:
        try:
            return json.loads(cache.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    import io

    from PIL import Image

    try:  # the bytes that were hashed: a file replaced since then can't be cached under them
        with Image.open(io.BytesIO(data)) as im:
            img = _normalise(im) if decode >= 2 else im.convert("RGB")
    except (OSError, ValueError, TypeError, SyntaxError, EOFError,
            Image.DecompressionBombError):  # as images._open: unreadable  # fmt: skip
        return None
    if img is None:  # too small to be a thumbnail, as for the other features
        return None
    if img.width > MAX_WIDTH:
        img = img.resize((MAX_WIDTH, max(1, round(img.height * MAX_WIDTH / img.width))))
    engine = _engine()  # outside the try: a missing install must still say how to fix it
    try:
        boxes, _ = engine(np.asarray(img))
        texts, area = [], 0.0
        for box, text, score in boxes or []:
            if float(score) < MIN_CONFIDENCE:
                continue
            pts = np.asarray(box, dtype=float)
            area += (pts[:, 0].max() - pts[:, 0].min()) * (pts[:, 1].max() - pts[:, 1].min())
            texts.append(str(text))
    except Exception as exc:  # noqa: BLE001 - one odd image mustn't stop a whole training run
        log.warning("OCR failed on %s (%s); treating it as unreadable", path, exc)
        if remember:
            _FAILED_DIGESTS.add((digest, decode))
        return FAILED
    result = {"text": " ".join(texts), "area": min(area / (img.width * img.height), 1.0)}
    if cache is not None:
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(result), encoding="utf-8")
        except OSError:
            pass
    return result


def ocr_features(paths: Sequence[Any], titles: Sequence[str]) -> np.ndarray:
    """``(n, OCR_DIM)`` features; rows without a readable thumbnail are all zero."""
    return _ocr_features(paths, titles)[0]


def _ocr_features(
    paths: Sequence[Any], titles: Sequence[str], decode: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """The features, and which rows OCR failed on (their text is unknown, not absent)."""
    out = np.zeros((len(paths), OCR_DIM), dtype=np.float32)
    failed = np.zeros(len(paths), dtype=bool)
    # each file once: a publish-time grid is 168 rows of one thumbnail, and in an API request
    # nothing is cached, so every row was another OCR pass (~0.5 s each)
    reads: dict[str, Any] = {}
    for i, (path, title) in enumerate(zip(paths, titles, strict=True)):
        key = None if no_path(path) else str(path)
        if key is None:
            read = None  # a missing path (None, NaN, pd.NA)
        elif key in reads:
            read = reads[key]
        else:
            read = reads[key] = read_thumbnail(path, decode)
        if read is FAILED:
            failed[i] = True
            continue
        if read is None:
            continue
        found = words(read["text"])
        in_title = set(words(title or ""))
        out[i] = [
            np.log1p(len(found)),
            read["area"],
            float(bool(found)),
            sum(w in in_title for w in found) / len(found) if found else 0.0,
        ]
    return out, failed


class OcrImageEncoder:
    """Any image encoder plus the OCR columns (titles are passed in by the feature pipeline)."""

    reads_text = True

    def __init__(self, base: Any) -> None:
        from .images import DECODE_VERSION

        self.base = base
        self.decode = DECODE_VERSION  # models saved before this have none: version 1
        _engine()  # fail now, not halfway through training, if RapidOCR is missing

    @property
    def kind(self) -> str:
        return f"{self.base.kind}+ocr"

    @property
    def output_dim(self) -> int:
        return self.base.output_dim + OCR_DIM

    def fit(self, paths: Sequence[Any]) -> OcrImageEncoder:
        self.base.fit(paths)
        return self

    def transform(
        self, paths: Sequence[Any], titles: Sequence[str] | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        emb, missing = self.base.transform(paths)
        extra, failed = _ocr_features(
            paths, titles if titles is not None else [""] * len(paths), getattr(self, "decode", 1)
        )
        missing = missing | failed  # an unread thumbnail's text is unknown: as a missing one
        extra[missing] = 0.0
        return np.concatenate([emb, extra], axis=1), missing
