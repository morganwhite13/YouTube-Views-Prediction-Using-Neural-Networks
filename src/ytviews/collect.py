"""Data-collection strategies built on :class:`~ytviews.youtube.YouTubeClient`.

All strategies end up in :func:`collect_channels`, which grabs the most recent uploads of each
channel. Sampling *many videos per channel* is deliberate: it lets the model learn how a given
video performs relative to the channel's typical video, which is the most useful question for a
creator ("will this upload beat my usual numbers?").
"""

from __future__ import annotations

import contextlib
import logging
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .store import VideoStore
from .youtube import MAX_IDS_PER_CALL as BATCH
from .youtube import QuotaExceeded, YouTubeClient, http_status, is_rate_limited, utcnow_iso

log = logging.getLogger(__name__)

# Channels hand-picked for the original (v1) project; kept as a sensible default seed list.
DEFAULT_SEED_CHANNELS = [
    "UCgRQHK8Ttr1j9xCEpCAlgbQ", "UCHnyfMqiRRG1u-2MsSQLbXA", "UCGfUuxBzB8E30XjCjOvji2w",
    "UCBJycsmduvYEL83R_U4JriQ", "UCvK4bOhULCpmLabd2pDMtnA", "UCc9CjaAjsMMvaSghZB7-Kog",
    "UCX6OQ3DkcsbYNE6H8uQQuVA", "UCQJWtTnAHhEG5w4uN0udnUQ", "UCL6JmiMXKoXS6bpP1D3bk8g",
    "UCZB6V9fUov0Mx_us3MWWILg", "UClyGlKOhDUooPJFy4v_mqPg", "UCw1SQ6QRRtfAhrN_cjkrOgA",
    "UCTkXRDQl0luXxVQrRQvWS6w", "UCLXo7UDZvByw2ixzpQCufnA", "UCAuk798iHprjTtwlClkFxMA",
    "UCimiUgDLbi6P17BdaCZpVbg", "UCDogdKl7t7NHzQ95aEwkdMw", "UC2C_jShtL725hvbm1arSV9w",
    "UCftwRNsjfRo08xYE31tkiyw", "UCyps-v4WNjWDnYRKmZ4BUGw", "UCsEukrAd64fqA7FjwkmZ_Dw",
    "UCq6VFHwMzcMXbuKyG7SQYIg", "UCTSRIY3GLFYIpkR2QwyeklA",
]  # fmt: skip


def keep_video(rec: dict[str, Any], language: str | None = "en", min_views: int = 0) -> bool:
    """Filter out live/upcoming streams, non-matching languages and hidden view counts."""
    if rec.get("views") is None or rec["views"] < min_views:
        return False
    if rec.get("live_broadcast") not in (None, "none"):
        return False
    lang = rec.get("default_language")
    return not (language and lang and not str(lang).lower().startswith(language.lower()))


def _filtered(records: Iterable[dict[str, Any]], **filters: Any) -> list[dict[str, Any]]:
    return [r for r in records if keep_video(r, **filters)]


def collect_channels(
    client: YouTubeClient,
    store: VideoStore,
    channel_ids: Iterable[str],
    *,
    max_videos_per_channel: int = 50,
    source: str = "channels",
    progress: Callable[[str], None] | None = None,
    skip_fresh_days: float = 0,
    **filters: Any,
) -> int:
    """Store channel stats and the latest ``max_videos_per_channel`` uploads of each channel.

    Channels collected less than ``skip_fresh_days`` ago are skipped to save quota.
    """
    channel_ids = list(dict.fromkeys(channel_ids))
    if skip_fresh_days > 0:
        fresh = recently_fetched(store, skip_fresh_days)
        skipped = [c for c in channel_ids if c in fresh]
        channel_ids = [c for c in channel_ids if c not in fresh]
        if skipped and progress:
            progress(
                f"Skipping {len(skipped)} channels collected in the last {skip_fresh_days:g} days"
            )
    if not channel_ids:
        return 0
    channels = []
    for i in range(0, len(channel_ids), BATCH):  # stored as they come: quota running out
        batch = client.channels(channel_ids[i : i + BATCH])  # keeps the batches paid for
        store.upsert_channels(batch)
        channels += batch
    total = 0
    for i, ch in enumerate(channels, 1):
        if not ch.get("uploads_playlist"):
            continue
        stored = 0
        try:
            ids = client.upload_ids(ch["uploads_playlist"], max_videos_per_channel)
            # stored a call's worth at a time: quota running out on a later one keeps these
            for j in range(0, len(ids), BATCH):
                videos = _filtered(client.videos(ids[j : j + BATCH]), **filters)
                stored += len(videos)
                total += store.upsert_videos(videos, source=source)
        except QuotaExceeded:
            raise
        except Exception as exc:
            # an API error for this channel (deleted or private playlist, a server error that
            # outlasted the retries) skips it; a network failure or a bug stops the run rather
            # than being logged once per channel behind a "success"
            # a rate limit that outlasted the back-off stops too: every next channel would hit
            # it and be skipped as if deleted
            if http_status(exc) is None or is_rate_limited(exc):
                raise
            log.warning("Skipping channel %s: %s", ch["channel_id"], exc)
            continue
        store.mark_uploads_collected(ch["channel_id"], utcnow_iso())
        if progress:
            progress(
                f"[{i}/{len(channels)}] {ch['channel_title'][:40]:<40} +{stored:>3} videos "
                f"(quota used: {client.quota_used})"
            )
    return total


def recently_fetched(store: VideoStore, days: float) -> set[str]:
    """Channels whose uploads were collected less than ``days`` ago."""
    now = datetime.now(timezone.utc)
    out = set()
    for cid, ts in store.uploads_collected_at().items():
        try:
            when = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        except ValueError:
            continue
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        if (now - when).total_seconds() < days * 86400:
            out.add(cid)
    return out


def collect_trending(
    client: YouTubeClient,
    store: VideoStore,
    *,
    regions: Iterable[str] = ("US",),
    category_ids: Iterable[str | None] = (None,),
    max_videos: int = 50,
    expand_channels: bool = True,
    max_videos_per_channel: int = 30,
    progress: Callable[[str], None] | None = None,
    skip_fresh_days: float = 0,
    **filters: Any,
) -> int:
    """Store trending videos and (optionally) the recent back-catalogue of their channels.

    Expanding to the channel's back-catalogue matters: trending videos alone are a heavily
    biased sample (they are all hits), which is one reason v1 struggled.
    """
    total = 0
    channel_ids: list[str] = []
    stopped: QuotaExceeded | None = None
    pairs, failed = 0, None
    try:
        for region in regions:
            for cat in category_ids:
                pairs += 1
                try:
                    found = client.trending(region=region, category_id=cat, max_videos=max_videos)
                except QuotaExceeded:
                    raise
                except Exception as exc:
                    # a category with no chart in a region, or an unknown region code: skip
                    # this pair, keep the rest; not a rate limit that outlasted the back-off,
                    # which every next pair would hit and be skipped for too
                    if http_status(exc) is None or is_rate_limited(exc):
                        raise
                    log.warning("Skipping trending %s/%s: %s", region, cat or "all", exc)
                    failed = (failed or 0) + 1
                    last_error = exc
                    continue
                vids = _filtered(found, **filters)
                total += store.upsert_videos(vids, source=f"trending:{region}:{cat or 'all'}")
                channel_ids += [v["channel_id"] for v in vids]
    except QuotaExceeded as exc:  # still sample the channels already found, as far as it goes
        stopped = exc
    if stopped is None and pairs and failed == pairs:
        # every pair refused: not "no chart here" but the key or the API (an invalid key is a
        # 400 too), which the caller reports as such instead of "stored 0 videos"
        raise last_error
    channel_ids = list(dict.fromkeys(channel_ids))
    if stopped is not None:
        if expand_channels and channel_ids:
            collect_channels(
                client, store, channel_ids, max_videos_per_channel=max_videos_per_channel,
                source="trending-channel", progress=progress, skip_fresh_days=skip_fresh_days,
                **filters,
            )  # fmt: skip
        raise stopped
    if expand_channels:
        total += collect_channels(
            client,
            store,
            channel_ids,
            max_videos_per_channel=max_videos_per_channel,
            source="trending-channel",
            progress=progress,
            skip_fresh_days=skip_fresh_days,
            **filters,
        )
    else:
        store.upsert_channels(client.channels(channel_ids))
    return total


def collect_search(
    client: YouTubeClient,
    store: VideoStore,
    queries: Iterable[str | None],
    *,
    category_id: str | None = None,
    channels_per_query: int = 25,
    max_videos_per_channel: int = 30,
    progress: Callable[[str], None] | None = None,
    skip_fresh_days: float = 0,
    **filters: Any,
) -> int:
    """Discover channels through search queries, then sample their uploads.

    Each query's channels are sampled before the next query's search, so running out of
    quota keeps what the searches already paid for (100 units a page).
    """
    total, seen = 0, set()
    for q in queries:
        stopped = None
        try:
            found = client.search_channel_ids(
                q, category_id=category_id, max_results=channels_per_query,
                language=filters.get("language", "en"),  # as keep_video defaults
            )  # fmt: skip
        except Exception as exc:  # mid-query: sample the pages already paid for, then stop
            found, stopped = getattr(exc, "channel_ids", None), exc
            if not found:
                raise
        new = [c for c in dict.fromkeys(found) if c not in seen]
        seen.update(new)
        total += collect_channels(
            client, store, new, max_videos_per_channel=max_videos_per_channel,
            source="search", progress=progress, skip_fresh_days=skip_fresh_days, **filters,
        )  # fmt: skip
        if stopped is not None:
            raise stopped
    return total


def refresh(client: YouTubeClient, store: VideoStore, include_channels: bool = True) -> int:
    """Re-fetch statistics for every stored video, adding a new snapshot for each one.

    Each API call's 50 videos are stored before the next call, so running out of quota
    part-way keeps everything fetched so far.
    """
    # Channels first (a few calls), then videos stalest first: a run that runs out of quota
    # still refreshes every channel, and the next one carries on with the videos it missed.
    if include_channels:
        channel_ids = store.channel_ids()
        for i in range(0, len(channel_ids), BATCH):
            store.upsert_channels(client.channels(channel_ids[i : i + BATCH]))
    ids, n = store.video_ids_stalest_first(), 0
    for i in range(0, len(ids), BATCH):
        asked = ids[i : i + BATCH]
        try:
            got = client.videos(asked)
        except QuotaExceeded:
            raise
        except Exception as exc:
            # an API error for this batch (a malformed stored id, a server error that
            # outlasted the retries): it goes to the back, or every next run would start
            # with it and fail again. A network failure or a rate limit still stops the run.
            if http_status(exc) is None or is_rate_limited(exc):
                raise
            log.warning("Skipping %d videos (%s...): %s", len(asked), asked[0], exc)
            store.mark_checked(asked, datetime.now(timezone.utc))
            continue
        n += store.upsert_videos(got, source="refresh")
        # deleted, private or hidden: sorted behind the others next time, not first again
        returned = {v["video_id"] for v in got if v.get("views") is not None}
        store.mark_checked([v for v in asked if v not in returned], datetime.now(timezone.utc))
    missing = store.known_channel_ids_without_stats()
    if missing:
        store.upsert_channels(client.channels(missing))
    return n


OFFLINE_AFTER = 8  # network errors in a row that mean "offline"


class _OfflineBreaker:
    """Stops a batch of youtube.com requests once it is clearly unreachable.

    Each request already handles its own failure; without this, a blackholed connection costs
    one timeout per stored video (hours for a large store), and callers' "skip when offline"
    branch (``except OSError``) never runs. After ``OFFLINE_AFTER`` network errors in a row
    (at the start or after a connection lost part-way), the rest are skipped and
    :meth:`check` raises OSError.
    """

    def __init__(self, what: str) -> None:
        self.what, self.lock = what, threading.Lock()
        self.misses, self.tripped = 0, False

    def network_error(self) -> None:
        with self.lock:
            self.misses += 1
            if self.misses >= OFFLINE_AFTER:
                self.tripped = True

    def ok(self) -> None:
        """The server answered (any HTTP answer, a 404 included)."""
        with self.lock:
            if not self.tripped:
                self.misses = 0

    def check(self) -> None:
        if self.tripped:
            raise OSError(f"{self.what} unreachable ({self.misses} network errors in a row)")


def _is_network_error(exc: BaseException) -> bool:
    # HTTPError is an answer from the server (404, ...), not a connection problem
    return isinstance(exc, OSError) and not isinstance(exc, urllib.error.HTTPError)


def _is_image(data: bytes) -> bool:
    import io

    from PIL import Image

    try:
        # decoded in full: verify() checks almost nothing in a JPEG, so a download cut short
        # was saved, and then skipped as "already downloaded" by every later run
        with Image.open(io.BytesIO(data)) as img:
            img.load()
        return True
    except Exception:
        return False


def _have_thumbnail(path: Path) -> bool:
    """A file is there that opens as an image (its header: cheap). An empty file or a saved
    error page, as older versions could leave, is fetched again."""
    from PIL import Image

    try:
        if path.stat().st_size == 0:
            return False
        with Image.open(path):
            return True
    except Exception:
        return False


def download_thumbnails(
    store: VideoStore, folder: str | Path, *, workers: int = 8, overwrite: bool = False
) -> tuple[int, int]:
    """Download thumbnails (no API quota needed) to ``<folder>/<video_id>.jpg``.

    Returns ``(downloaded, failed)``.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    todo = {
        vid: url
        for vid, url in store.thumbnail_urls().items()
        if overwrite or not _have_thumbnail(folder / f"{vid}.jpg")
    }

    breaker = _OfflineBreaker("the thumbnail server")

    def fetch(item: tuple[str, str]) -> bool:
        vid, url = item
        if breaker.tripped:
            return False
        try:
            with urllib.request.urlopen(url, timeout=15) as resp:
                data = resp.read()
            breaker.ok()
            if not _is_image(data):  # an empty body or a proxy's HTML page: not saved, or it
                log.debug("thumbnail %s: not an image", vid)  # would never be fetched again
                return False
        except Exception as exc:
            if _is_network_error(exc):
                breaker.network_error()
            elif isinstance(exc, urllib.error.HTTPError):
                breaker.ok()  # the server answered (a 404 for a removed video): it is reachable
            log.debug("thumbnail %s failed: %s", vid, exc)
            return False
        # write then rename, so a failed write can't leave a truncated file that later runs
        # would skip as "already downloaded". A local failure (disk full, no permission) is
        # not the server being unreachable: it is reported as itself.
        tmp = folder / f"{vid}.jpg.part"
        try:
            tmp.write_bytes(data)
            tmp.replace(folder / f"{vid}.jpg")
        except OSError as exc:
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
            write_errors.append(exc)
            return False
        return True

    write_errors: list[OSError] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(fetch, todo.items()))
    if write_errors:
        log.warning("%d thumbnails could not be saved in %s: %s", len(write_errors), folder,
                    write_errors[0])  # fmt: skip
    breaker.check()
    return sum(results), len(results) - sum(results)


SHORTS_URL = "https://www.youtube.com/shorts/{}"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):  # noqa: D401 - urllib hook
        return None


def is_short(
    video_id: str, opener: Any = None, timeout: float = 10, breaker: Any = None
) -> bool | None:
    """Ask youtube.com whether a video is a Short (no API quota).

    ``/shorts/<id>`` answers 200 for a Short and redirects to ``/watch`` for anything else.
    Returns None when the answer is unclear (network error, unexpected status, or a redirect
    elsewhere, such as the cookie-consent page YouTube shows in some regions, which would
    otherwise mark every video "not a Short").
    """
    opener = opener or urllib.request.build_opener(_NoRedirect)
    request = urllib.request.Request(SHORTS_URL.format(video_id), method="HEAD")
    try:
        with opener.open(request, timeout=timeout) as resp:
            status, headers = resp.status, getattr(resp, "headers", None)
    except urllib.error.HTTPError as exc:  # redirects surface as HTTPError without a handler
        status, headers = exc.code, exc.headers
    except Exception as exc:  # noqa: BLE001
        if breaker is not None and _is_network_error(exc):
            breaker.network_error()
        log.debug("shorts check for %s failed: %s", video_id, exc)
        return None
    if breaker is not None:
        breaker.ok()  # youtube.com answered
    if status == 200:
        return True
    location = (headers.get("Location") if headers else None) or ""
    if 300 <= status < 400 and urllib.parse.urlsplit(location).path.endswith("/watch"):
        return False
    return None


def detect_shorts(
    store: VideoStore, *, workers: int = 8, recheck: bool = False, opener: Any = None
) -> dict[str, int]:
    """Fill the ``is_short`` flag for stored videos. Returns counts per outcome."""
    ids = store.video_ids() if recheck else store.video_ids_without_short_flag()
    breaker = _OfflineBreaker("youtube.com")

    def check(v: str) -> bool | None:
        return None if breaker.tripped else is_short(v, opener, breaker=breaker)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        flags = dict(zip(ids, pool.map(check, ids), strict=True))
    store.set_short_flags({k: v for k, v in flags.items() if v is not None})
    breaker.check()  # after saving what did come back
    values = list(flags.values())
    return {"shorts": values.count(True), "not_shorts": values.count(False),
            "unknown": values.count(None)}  # fmt: skip
