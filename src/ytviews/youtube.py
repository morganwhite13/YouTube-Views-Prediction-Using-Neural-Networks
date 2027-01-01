"""Thin, quota-aware wrapper around the YouTube Data API v3.

Compared to the v1 script this client:

* batches ``videos.list`` / ``channels.list`` calls 50 ids at a time (v1 issued one request per
  video *and* one per video's channel),
* walks a channel's uploads playlist (1 quota unit per 50 videos) instead of ``search.list``
  (100 units per page),
* records *when* statistics were fetched, so a video's age at observation time is known exactly,
* retries transient errors and stops cleanly when the daily quota is exhausted.
"""

from __future__ import annotations

import random
import re
import socket
import time
from collections.abc import Iterable, Iterator
from datetime import datetime, timezone
from typing import Any

# Documented quota costs: https://developers.google.com/youtube/v3/determine_quota_cost
COST_LIST = 1
COST_SEARCH = 100
SEARCH_MAX_PAGES = 3  # caps one query at 300 units
# Libraries whose status-less errors are transport failures (retried). OSError covers sockets,
# timeouts, TLS and connection resets; google-auth's TransportError is matched by name.
_TRANSPORT_MODULES = {"httplib2", "http", "ssl", "urllib3", "requests"}
MAX_IDS_PER_CALL = 50

_DURATION_RE = re.compile(
    r"^P(?:(?P<weeks>\d+)W)?(?:(?P<days>\d+)D)?(?:T(?:(?P<hours>\d+)H)?(?:(?P<minutes>\d+)M)?(?:(?P<seconds>\d+)S)?)?$"
)


class QuotaExceeded(RuntimeError):
    """Raised when the API reports that the daily quota (or our local budget) is used up."""


def parse_duration(value: str | None) -> float | None:
    """Convert an ISO-8601 duration such as ``PT1H2M3S`` into seconds."""
    if not value:
        return None
    match = _DURATION_RE.match(value)
    if not match:
        return None
    parts = {k: int(v) if v else 0 for k, v in match.groupdict().items()}
    return float(
        parts["weeks"] * 604800
        + parts["days"] * 86400
        + parts["hours"] * 3600
        + parts["minutes"] * 60
        + parts["seconds"]
    )


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def parse_video(item: dict[str, Any], fetched_at: str) -> dict[str, Any]:
    """Flatten a ``videos.list`` item into the record format stored in the database."""
    snippet = item.get("snippet", {})
    stats = item.get("statistics", {})
    details = item.get("contentDetails", {})
    thumbs = snippet.get("thumbnails", {})
    thumb = (thumbs.get("high") or thumbs.get("medium") or thumbs.get("default") or {}).get("url")
    return {
        "video_id": item["id"],
        "channel_id": snippet.get("channelId"),
        "channel_title": snippet.get("channelTitle", ""),
        "title": snippet.get("title", ""),
        "description": snippet.get("description", ""),
        "tags": "|".join(snippet.get("tags", []) or []),
        "category_id": str(snippet.get("categoryId", "")),
        "published_at": snippet.get("publishedAt"),
        "default_language": snippet.get("defaultLanguage") or snippet.get("defaultAudioLanguage"),
        "live_broadcast": snippet.get("liveBroadcastContent", "none"),
        "duration_s": parse_duration(details.get("duration")),
        "definition": details.get("definition"),
        "caption": 1 if details.get("caption") == "true" else 0,
        "thumbnail_url": thumb,
        "views": _int_or_none(stats.get("viewCount")),
        "likes": _int_or_none(stats.get("likeCount")),
        "comments": _int_or_none(stats.get("commentCount")),
        "fetched_at": fetched_at,
    }


def parse_channel(item: dict[str, Any], fetched_at: str) -> dict[str, Any]:
    snippet = item.get("snippet", {})
    stats = item.get("statistics", {})
    playlists = item.get("contentDetails", {}).get("relatedPlaylists", {})
    hidden = bool(stats.get("hiddenSubscriberCount", False))
    return {
        "channel_id": item["id"],
        "channel_title": snippet.get("title", ""),
        "country": snippet.get("country"),
        "channel_published_at": snippet.get("publishedAt"),
        "subscribers": None if hidden else _int_or_none(stats.get("subscriberCount")),
        "channel_views": _int_or_none(stats.get("viewCount")),
        "channel_video_count": _int_or_none(stats.get("videoCount")),
        "uploads_playlist": playlists.get("uploads"),
        "fetched_at": fetched_at,
    }


def _chunks(items: list[str], size: int) -> Iterator[list[str]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def is_network_error(exc: BaseException) -> bool:
    """A transport failure (offline, DNS, TLS, a reset): httplib2's errors are not OSErrors."""
    return (
        isinstance(exc, OSError)
        or type(exc).__module__.split(".")[0] in _TRANSPORT_MODULES
        or type(exc).__name__ == "TransportError"  # google.auth.exceptions
    )


def never_sent(exc: BaseException) -> bool:
    """A failure before the request left this machine (no DNS, connection refused, a TLS
    handshake): YouTube never saw it, so it costs no quota."""
    import ssl

    return isinstance(exc, (socket.gaierror, ConnectionRefusedError, ssl.SSLError)) or (
        type(exc).__name__ in ("ServerNotFoundError", "NameResolutionError", "ConnectTimeoutError")
    )


_KEY = re.compile(r"([?&]key=)[^&\s>'\"]+")


def redact(exc: BaseException) -> BaseException:
    """``exc`` without the API key: an HttpError's text is its request URL, which has
    ``key=...`` in it (the client is built with a developer key), and it is logged, printed
    and chained into tracebacks."""
    uri = getattr(exc, "uri", None)
    if isinstance(uri, str):
        exc.uri = _KEY.sub(r"\1REDACTED", uri)
    if exc.args:
        exc.args = tuple(_KEY.sub(r"\1REDACTED", a) if isinstance(a, str) else a
                         for a in exc.args)  # fmt: skip
    return exc


def is_rate_limited(exc: BaseException) -> bool:
    """YouTube's per-user or per-100-seconds limits (403 rateLimitExceeded, or 429)."""
    status = http_status(exc)
    text = str(getattr(exc, "content", b"") or "")
    return status == 429 or (
        status == 403 and ("rateLimitExceeded" in text or "userRateLimitExceeded" in text)
    )


def _retry_after(exc: BaseException) -> float | None:
    resp = getattr(exc, "resp", None)
    try:
        value = resp.get("retry-after") if hasattr(resp, "get") else None
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


MAX_RETRY_WAIT_S = 120.0  # a Retry-After beyond this isn't waited out: the error surfaces


def is_api_failure(exc: BaseException) -> bool:
    """An error from reaching the API at all: an HTTP error (a bad key, 403) or the network."""
    return http_status(exc) is not None or is_network_error(exc)


def http_status(exc: BaseException) -> int | None:
    """The HTTP status of an API error (googleapiclient's HttpError), else None."""
    status = getattr(getattr(exc, "resp", None), "status", None)
    try:
        return int(status) if status is not None else None
    except (TypeError, ValueError):
        return None


class YouTubeClient:
    """Minimal YouTube Data API client.

    ``service`` can be injected (e.g. a fake in tests); otherwise one is built from ``api_key``.
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        service: Any = None,
        quota_budget: int = 9_000,
        max_retries: int = 4,
    ) -> None:
        if service is None:
            if not api_key:
                raise ValueError(
                    "A YouTube Data API key is required. Set YOUTUBE_API_KEY in your environment "
                    "or .env file (see .env.example)."
                )
            try:
                from googleapiclient.discovery import build
            except ImportError as exc:  # pragma: no cover - depends on optional extra
                raise ImportError(
                    "google-api-python-client is not installed; run `pip install ytviews[youtube]`"
                ) from exc
            service = build("youtube", "v3", developerKey=api_key, cache_discovery=False)
        self._service = service
        self.quota_budget = quota_budget
        self.quota_used = 0
        self.max_retries = max_retries

    # ------------------------------------------------------------------ low level
    def _execute(self, request: Any, cost: int) -> dict[str, Any]:
        if self.quota_used + cost > self.quota_budget:
            raise QuotaExceeded(
                f"Local quota budget of {self.quota_budget} units reached "
                f"({self.quota_used} used). Raise --quota-budget or try again tomorrow."
            )
        delay = 1.0
        for attempt in range(self.max_retries + 1):
            try:
                response = request.execute()
                self.quota_used += cost
                return response
            except Exception as exc:  # googleapiclient.errors.HttpError, socket errors, ...
                redact(exc)  # before anything logs, prints or chains it
                status = http_status(exc)
                # YouTube charges failed requests too: one with a status reached it, and a
                # timeout or reset may have (counted, so the budget stops before the real
                # quota); one that never left the machine (offline, DNS) cost nothing
                if status is not None or (is_network_error(exc) and not never_sent(exc)):
                    self.quota_used += cost
                text = str(getattr(exc, "content", b"") or exc)
                if status == 403 and ("quotaExceeded" in text or "dailyLimitExceeded" in text):
                    raise QuotaExceeded("YouTube API daily quota exhausted.") from exc
                # Retry what can pass: server and rate-limit statuses (including YouTube's
                # per-user 403s) and network failures. A bug (TypeError, KeyError...) is raised
                # at once instead of after ~15 s of back-off.
                rate_limited = status == 403 and (
                    "rateLimitExceeded" in text or "userRateLimitExceeded" in text
                )
                # Without an HTTP status, only transport failures are worth a back-off; bugs
                # and permanent errors (revoked credentials: RefreshError) surface at once.
                network = status is None and is_network_error(exc)
                retriable = rate_limited or network or status in (429, 500, 502, 503, 504)
                if not retriable or attempt == self.max_retries:
                    raise
                if self.quota_used + cost > self.quota_budget:
                    if network:  # offline: say so, not "raise --quota-budget"
                        raise
                    raise QuotaExceeded(
                        f"Local quota budget of {self.quota_budget} units reached while retrying "
                        f"({self.quota_used} used)."
                    ) from exc
                wait = _retry_after(exc)
                if wait is not None and wait > MAX_RETRY_WAIT_S:
                    raise
                # jittered, so parallel runs don't retry in step; the server's Retry-After wins
                time.sleep(max(wait or 0.0, delay * random.uniform(0.75, 1.25)))
                delay *= 2
        raise AssertionError("unreachable")

    # ------------------------------------------------------------------ resources
    def videos(self, video_ids: Iterable[str]) -> list[dict[str, Any]]:
        """Fetch full metadata + statistics for any number of videos (50 per request)."""
        ids = list(dict.fromkeys(v for v in video_ids if v))
        out: list[dict[str, Any]] = []
        for chunk in _chunks(ids, MAX_IDS_PER_CALL):
            fetched_at = utcnow_iso()
            resp = self._execute(
                self._service.videos().list(
                    part="snippet,statistics,contentDetails", id=",".join(chunk), maxResults=50
                ),
                COST_LIST,
            )
            out.extend(parse_video(item, fetched_at) for item in resp.get("items", []))
        return out

    def channels(self, channel_ids: Iterable[str]) -> list[dict[str, Any]]:
        ids = list(dict.fromkeys(c for c in channel_ids if c))
        out: list[dict[str, Any]] = []
        for chunk in _chunks(ids, MAX_IDS_PER_CALL):
            fetched_at = utcnow_iso()
            resp = self._execute(
                self._service.channels().list(
                    part="snippet,statistics,contentDetails", id=",".join(chunk), maxResults=50
                ),
                COST_LIST,
            )
            out.extend(parse_channel(item, fetched_at) for item in resp.get("items", []))
        return out

    def upload_ids(self, uploads_playlist: str, max_videos: int = 50) -> list[str]:
        """Most recent video ids from a channel's uploads playlist."""
        ids: list[str] = []
        token = None
        seen: set[str] = set()  # a page that hands back a token already used would loop
        while len(ids) < max_videos:
            resp = self._execute(
                self._service.playlistItems().list(
                    part="contentDetails",
                    playlistId=uploads_playlist,
                    maxResults=min(50, max_videos - len(ids)),
                    pageToken=token,
                ),
                COST_LIST,
            )
            ids.extend(i["contentDetails"]["videoId"] for i in resp.get("items", []))
            token = resp.get("nextPageToken")
            if not token or token in seen:
                break
            seen.add(token)
        return ids[:max_videos]

    def trending(
        self, region: str = "US", category_id: str | None = None, max_videos: int = 50
    ) -> list[dict[str, Any]]:
        """Videos on the "most popular" chart (already include full metadata)."""
        out: list[dict[str, Any]] = []
        token = None
        seen: set[str] = set()
        while len(out) < max_videos:
            kwargs: dict[str, Any] = {
                "part": "snippet,statistics,contentDetails",
                "chart": "mostPopular",
                "regionCode": region,
                "maxResults": min(50, max_videos - len(out)),
                "pageToken": token,
            }
            if category_id:
                kwargs["videoCategoryId"] = category_id
            fetched_at = utcnow_iso()
            resp = self._execute(self._service.videos().list(**kwargs), COST_LIST)
            out.extend(parse_video(item, fetched_at) for item in resp.get("items", []))
            token = resp.get("nextPageToken")
            if not token or token in seen:
                break
            seen.add(token)
        return out[:max_videos]

    def search_channel_ids(
        self,
        query: str | None = None,
        *,
        category_id: str | None = None,
        max_results: int = 50,
        language: str | None = "en",
        region: str | None = None,
    ) -> list[str]:
        """Discover up to ``max_results`` channels via video search (expensive: 100 units per
        page of 50 videos). Several videos often share a channel, so it reads further pages
        until it has enough channels, at most ``SEARCH_MAX_PAGES``."""
        kwargs: dict[str, Any] = {
            "part": "snippet",
            "type": "video",
            "maxResults": 50,
            "safeSearch": "moderate",
        }
        if language:  # None or "": any language
            kwargs["relevanceLanguage"] = language
        if query:
            kwargs["q"] = query
        if category_id:
            kwargs["videoCategoryId"] = category_id
        if region:
            kwargs["regionCode"] = region
        found: dict[str, None] = {}
        for _ in range(SEARCH_MAX_PAGES):
            try:
                resp = self._execute(self._service.search().list(**kwargs), COST_SEARCH)
            except Exception as exc:
                # pages already read were paid for: the caller can still sample their channels
                # (quota running out, or a server or network error that outlasted the retries)
                exc.channel_ids = list(found)[:max_results]
                raise
            before = len(found)
            found.update(dict.fromkeys(i["snippet"]["channelId"] for i in resp.get("items", [])))
            token = resp.get("nextPageToken")
            # stop when there are enough, or when a page found no new channel (more pages would
            # likely be the same few channels again, at 100 units each)
            if len(found) >= max_results or not token or len(found) == before:
                break
            kwargs["pageToken"] = token
        return list(found)[:max_results]
