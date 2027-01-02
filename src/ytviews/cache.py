"""On-disk cache for pretrained-model embeddings.

Encoding thousands of titles with a sentence-transformer (or thumbnails with CLIP) on a CPU
takes minutes, and a training run encodes the same texts several times (train split, refit,
every tuning trial). Embeddings are cached by a hash of the *content* (the text, or the image
file's bytes), per model, in a small SQLite file.

Location: ``$YTVIEWS_CACHE_DIR`` (default ``~/.cache/ytviews``). Set ``YTVIEWS_CACHE=0`` to
disable. Thumbnail face detection is cached the same way; the offline TF-IDF encoder is fast
and not cached, and plain image statistics are remembered in memory for the run (see
``images._cached_stats``).
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import logging
import os
import sqlite3
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


def cache_dir() -> Path:
    return Path(os.environ.get("YTVIEWS_CACHE_DIR", Path.home() / ".cache" / "ytviews"))


_REQUEST = contextvars.ContextVar("ytviews_request", default=False)


def enabled() -> bool:
    """Whether to use the on-disk cache: not inside an API request (see :func:`request`)."""
    if _REQUEST.get():
        return False
    return os.environ.get("YTVIEWS_CACHE", "1").lower() not in ("0", "false", "no", "off")


def in_request() -> bool:
    return _REQUEST.get()


@contextlib.contextmanager
def request():
    """Encoding for a caller's request: nothing is kept, on disk or in memory. Otherwise any
    caller could fill the disk with one cache entry per uploaded thumbnail or title, and the
    caches would keep other people's unpublished drafts."""
    token = _REQUEST.set(True)
    try:
        yield
    finally:
        _REQUEST.reset(token)


def enter_request() -> None:
    """For code that only ever serves callers' inputs (the web app's script run): the rest of
    the current context keeps nothing, as inside :func:`request`."""
    _REQUEST.set(True)


def text_key(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def no_path(path) -> bool:
    """True for a missing path: None, NaN, pandas' NA (string/Arrow columns) or empty."""
    if path is None:
        return True
    try:
        if path != path:  # NaN
            return True
    except TypeError:  # pd.NA: its truth value is ambiguous
        return True
    return not str(path)


def file_key(path) -> str | None:
    """Hash of a file's bytes, or None when there is no readable file."""
    if no_path(path):
        return None
    try:
        return hashlib.sha1(Path(path).read_bytes()).hexdigest()
    except (OSError, ValueError, TypeError):
        return None


class EmbeddingCache:
    """One SQLite connection to the cache file; use as a context manager so it is closed."""

    def __init__(self, namespace: str, directory: Path | None = None) -> None:
        directory = directory or cache_dir()
        directory.mkdir(parents=True, exist_ok=True)
        self.namespace = namespace
        # A generous timeout lets concurrent writers (API threads, parallel runs) take turns.
        self.conn = sqlite3.connect(directory / "embeddings.sqlite", timeout=30)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS emb (ns TEXT, key TEXT, vec BLOB, PRIMARY KEY (ns, key))"
        )

    def __enter__(self) -> EmbeddingCache:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self.conn.close()

    def get_many(self, keys: Sequence[str]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        unique = list(dict.fromkeys(keys))
        for i in range(0, len(unique), 500):
            chunk = unique[i : i + 500]
            rows = self.conn.execute(
                f"SELECT key, vec FROM emb WHERE ns = ? AND key IN ({','.join('?' * len(chunk))})",
                [self.namespace, *chunk],
            )
            # a torn write or another tool's row (not whole float32s, or NULL) is a miss, encoded
            # again, not an error that stops the run the cache is only there to speed up
            out.update({k: np.frombuffer(v, dtype=np.float32) for k, v in rows
                        if isinstance(v, bytes) and len(v) % 4 == 0})  # fmt: skip
        return out

    def put_many(self, items: dict[str, np.ndarray]) -> None:
        with self.conn:
            self.conn.executemany(
                "INSERT OR REPLACE INTO emb VALUES (?, ?, ?)",
                [
                    (self.namespace, k, np.asarray(v, np.float32).tobytes())
                    for k, v in items.items()
                ],
            )

    def size(self) -> int:
        q = "SELECT COUNT(*) FROM emb WHERE ns = ?"
        return int(self.conn.execute(q, [self.namespace]).fetchone()[0])


def cached_encode(
    namespace: str,
    keys: Sequence[str],
    items: Sequence,
    encode: Callable[[list], np.ndarray],
    dim: int,
) -> np.ndarray:
    """Encode ``items`` (identified by ``keys``), reusing cached vectors and de-duplicating.

    ``encode`` receives only the unique, uncached items; it may return a NaN row for an item it
    could not encode, which is passed through and never cached. The cache is an optimisation:
    if it can't be read or written (locked, read-only disk), encoding still succeeds.
    """
    out = np.zeros((len(items), dim), dtype=np.float32)
    if not items:
        return out
    cache = None
    known: dict[str, np.ndarray] = {}
    if enabled():
        try:
            cache = EmbeddingCache(namespace)
            # a vector of another length (a model swapped under the same name, a feature
            # count that changed, a truncated blob) is re-encoded rather than crashing below
            known = {k: v for k, v in cache.get_many(keys).items() if np.size(v) == dim}
        except (sqlite3.Error, OSError) as exc:
            log.warning("embedding cache unavailable (%s); encoding without it", exc)
            cache = None
    try:
        todo = {}
        for key, item in zip(keys, items, strict=True):
            if key not in known and key not in todo:
                todo[key] = item
        if todo:
            fresh = np.asarray(encode(list(todo.values())), dtype=np.float32)
            new = dict(zip(todo, fresh, strict=True))
            known.update(new)
            if cache:
                try:
                    cache.put_many({k: v for k, v in new.items() if np.isfinite(v).all()})
                except sqlite3.Error as exc:
                    log.warning("could not write the embedding cache (%s)", exc)
    finally:
        if cache:
            cache.close()
    for i, key in enumerate(keys):
        out[i] = known[key]
    return out
