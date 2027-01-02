"""Saved drafts for the web app: a video's inputs under a name, in one small JSON file.

The file is ``$YTVIEWS_DRAFTS`` or ``~/.ytviews/drafts.json``. Each draft is the form's
fields as plain values (title, description, tags, category, length, channel numbers...), so the
file stays readable and survives app and model changes.
"""

from __future__ import annotations

import contextlib
import json
import locale
import logging
import math
import os
import re
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

MAX_DRAFTS = 200
MAX_NAME = 80
# The web app serves every browser session from threads of one process: saves and deletes
# (read, change, write the whole file) must not interleave.
_LOCK = threading.Lock()


@contextlib.contextmanager
def _locked(path: Path):
    """The thread lock, and a lock on a file beside the drafts: two app processes sharing the
    file (two ``streamlit run``, or several workers) would each read the old file, write, and
    lose the other's save. Where file locks aren't available, the thread lock alone."""
    with _LOCK:
        try:
            import fcntl
        except ImportError:  # Windows: one process per drafts file, as before
            yield
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path.with_name(path.name + ".lock"), "a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)


def drafts_path() -> Path:
    return Path(os.environ.get("YTVIEWS_DRAFTS") or Path.home() / ".ytviews" / "drafts.json")


def load_drafts(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Name -> fields, newest first. A missing or unreadable file is no drafts."""
    try:
        return _read(path or drafts_path())
    except (OSError, ValueError):
        return {}


def _decode(raw: bytes) -> str:
    """UTF-8, or the locale's encoding for a file written by an older ytviews on Windows.

    Anything else raises (a save then stops) rather than being decoded into garbled text that
    the next save would make permanent.
    """
    try:
        return raw.decode("utf-8-sig")  # -sig: Notepad's byte-order mark is not part of the JSON
    except UnicodeDecodeError:
        # a file with any valid UTF-8 multi-byte character is UTF-8 with a damaged byte, not an
        # old locale-encoded file: cp1252 would decode it all and the next save keep it garbled
        if _UTF8_MULTIBYTE.search(raw):
            raise
        # the ANSI code page even in UTF-8 mode (the default from Python 3.15), where
        # getpreferredencoding says utf-8
        getencoding = getattr(locale, "getencoding", None)
        encoding = getencoding() if getencoding else locale.getpreferredencoding(False)
        if encoding.lower().replace("-", "") == "utf8":
            raise
        return raw.decode(encoding)


_UTF8_MULTIBYTE = re.compile(
    rb"[\xc2-\xdf][\x80-\xbf]|[\xe0-\xef][\x80-\xbf]{2}|[\xf0-\xf4][\x80-\xbf]{3}"
)


class DraftsUnreadable(OSError):
    """The drafts file exists but can't be read or decoded; it is left as it is."""


def _read(path: Path, quarantine: bool = False) -> dict[str, dict[str, Any]]:
    """Name -> fields. Only a missing file is no drafts: an unreadable one (locked, no access)
    raises, so a save never replaces it. With ``quarantine`` (saves, under the lock), a corrupt
    file is kept beside it under a new name and the save starts afresh; otherwise it raises."""
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return {}
    except OSError as exc:
        raise DraftsUnreadable(f"can't read the saved drafts in {path}: {exc}") from exc
    try:  # an undecodable file stops a save, never replaced (it may be recoverable)
        text = _decode(raw)
    except UnicodeDecodeError as exc:
        raise DraftsUnreadable(
            f"the saved drafts in {path} aren't valid text; fix or move the file to save drafts"
        ) from exc
    try:
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("not a JSON object")
    except ValueError:
        if not quarantine:
            raise
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        backup = path.with_name(f"{path.name}.corrupt-{stamp}")
        os.replace(path, backup)
        log.warning("%s could not be read; kept it as %s and started afresh", path, backup)
        return {}
    return _newest_first({str(k): v for k, v in data.items() if isinstance(v, dict)})


def save_draft(
    name: str, fields: dict[str, Any], path: Path | None = None, suffix: str = ""
) -> str:
    """Save (or overwrite) a draft; returns the name it was saved under.

    ``suffix`` (such as " (plan)") survives the name being shortened to ``MAX_NAME``, so it
    can't collide with a draft of the same long title.
    """
    path = path or drafts_path()
    name = " ".join(str(name).split()) or " ".join(str(fields.get("title") or "Untitled").split())
    room = MAX_NAME - len(suffix)
    cut = len(name) > room
    stem = name[:room].rstrip()
    name = stem + suffix
    with _locked(path):
        drafts = _read(path, quarantine=True)
        # two long titles sharing their first MAX_NAME characters: number the second rather
        # than overwrite the first (re-saving the same title still overwrites its draft)
        n = 2
        while cut and name in drafts and drafts[name].get("title") != fields.get("title"):
            tag = f" ({n})"
            name = stem[: room - len(tag)].rstrip() + tag + suffix
            n += 1
        drafts[name] = {**fields, "saved_at": datetime.now(timezone.utc).isoformat()}
        _write(path, dict(list(_newest_first(drafts).items())[:MAX_DRAFTS]))
    return name


def delete_draft(name: str, path: Path | None = None) -> bool:
    path = path or drafts_path()
    with _locked(path):
        drafts = _read(path)
        if name not in drafts:
            return False
        del drafts[name]
        _write(path, drafts)
    return True


def _newest_first(drafts: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return dict(sorted(drafts.items(), key=lambda kv: str(kv[1].get("saved_at", "")), reverse=True))


def _write(path: Path, drafts: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".drafts-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(drafts, f, indent=2, ensure_ascii=False)
        for attempt in range(5):  # never leave a half-written file
            try:
                os.replace(tmp, path)
                break
            except PermissionError:  # Windows: another session is reading the file right now
                if attempt == 4:
                    raise
                time.sleep(0.05 * (attempt + 1))
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def range_sentence(
    low: str,
    high: str,
    days: float,
    unit: str,
    coverage: float | None = None,
    nominal: float = 0.8,
) -> str:
    """What a predicted range means, in plain words (``low``/``high`` already formatted).

    ``nominal`` is the share of outcomes the range is built to contain (0.8 for p10-p90);
    ``coverage`` is how often it actually did on held-out videos, when known.
    """
    text = (
        f"Most videos like this ({round(nominal * 10):g} in 10) end up between **{low}** and "
        f"**{high}** {unit} after {days:g} days; the middle estimate is the single most likely "
        "value."
    )
    if coverage is not None:
        text += (
            " On videos held out from training, the true count landed inside the range "
            f"{coverage:.0%} of the time."
        )
    return text


# 12,345 and Indian grouping (1,00,000 = one lakh), each with an optional decimal part
_THOUSANDS = re.compile(r"^(\d{1,3}(,\d{3})+|\d{1,2}(,\d{2})*,\d{3})(\.\d+)?$")


def parse_view_counts(text: str) -> tuple[list[float], list[str]]:
    """View counts typed by a person: one per line, or comma/space separated.

    ``12,345`` is one number (a thousands separator), not 12 and 345; anything that isn't a
    finite count >= 0 is returned in the second list so the caller can say it was ignored.
    """
    values, ignored = [], []
    for token in text.split():  # lines and spaces
        token = token.strip(",")  # "12,345, 6,789": the separator belongs to the list
        parts = [token] if _THOUSANDS.match(token) else token.split(",")
        for part in filter(None, (p.strip() for p in parts)):
            try:
                v = float(part.replace(",", "").replace("_", ""))
            except ValueError:
                ignored.append(part)
                continue
            if math.isfinite(v) and v >= 0:
                values.append(v)
            else:
                ignored.append(part)
    return values, ignored
