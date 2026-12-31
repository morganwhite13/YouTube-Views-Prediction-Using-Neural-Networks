"""HTTP API.  Run with ``ytviews serve`` (or ``uvicorn ytviews.api:app``).

Endpoints (JSON in, JSON out; interactive docs at ``/docs``):

* ``GET  /health``   - liveness
* ``GET  /model``    - what the loaded model was trained on and how well it scored
* ``POST /predict``  - prediction range + growth trajectory for one video
* ``POST /compare``  - rank alternative titles for one video
* ``POST /explain``  - per-feature-group effects behind a prediction
* ``POST /suggest``  - generate and rank title ideas
* ``POST /track``    - forecast a live video's views from its views so far
* ``POST /publish-times`` - predicted views for each weekday x hour slot

Configuration (environment variables, or ``create_app`` arguments):

* ``YTVIEWS_API_KEY``       - if set, every endpoint except ``/health`` requires the header
  ``X-API-Key: <value>``. Set it whenever the service is reachable by anyone but you.
* ``YTVIEWS_CORS_ORIGINS``  - comma-separated origins allowed to call the API from a browser.
* ``YTVIEWS_ALLOW_LLM=1``   - allow ``/suggest`` with ``use_llm`` (each call is a paid Claude
  request on the server's Anthropic account); refused otherwise.
* ``YTVIEWS_API_DOCS=0``    - turn off the interactive docs (``/docs``, ``/redoc``) and the
  ``/openapi.json`` schema, which are public even when an API key is set.
"""

from __future__ import annotations

import base64
import binascii
import hmac
import io
import json
import logging
import math
import os
import tempfile
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Security
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field, field_validator, model_validator

from . import __version__
from .features import OutdatedModelError
from .predictor import (
    Predictor,
    VideoInput,
    is_incompatible_save,
    model_files_age,
    model_stamp,
)

log = logging.getLogger(__name__)

# A model saved or copied in place changes its files one after another; a reload waits until
# they have stayed the same for this long, so it never loads new files mixed with old ones.
RELOAD_SETTLE_S = 2.0

MAX_THUMBNAIL_BYTES = 2_000_000
# a request body: /plan's draft and five alternative thumbnails in base64, plus text
MAX_BODY_BYTES = 6 * (MAX_THUMBNAIL_BYTES * 4 // 3 + 4) + 1_000_000
# A small, highly compressible PNG can declare an enormous image that is only decoded
# later; YouTube thumbnails are at most 1280x720, so anything far beyond that is refused.
MAX_THUMBNAIL_PIXELS = 4096 * 4096
ALLOWED_FORMATS = ("JPEG", "PNG", "WEBP")


class Video(BaseModel):
    title: str = Field(..., min_length=1, max_length=300,
                       examples=["I Survived 100 Days in Minecraft"])  # fmt: skip
    subscribers: float | None = Field(None, ge=0, le=1e10, examples=[250_000])
    description: str = Field("", max_length=10_000)
    tags: list[Annotated[str, Field(max_length=100)]] = Field([], max_length=100)
    category_id: str = Field("24", max_length=10, description="YouTube category id, e.g. 20")
    duration_s: float | None = Field(None, ge=0, le=86_400 * 2)
    published_at: datetime | None = Field(
        None, description="Between 2005 and 2100; give a UTC offset (without one it is read as UTC)"
    )
    age_days: float = Field(7.0, gt=0, le=3650, description="Predict views N days after upload")
    channel_video_count: float | None = Field(None, ge=0, le=1e7)
    channel_total_views: float | None = Field(None, ge=0, le=1e13)
    recent_video_views: list[Annotated[float, Field(ge=0, le=1e12)]] = Field(
        [], max_length=50, description="Recent uploads' views, newest first"
    )
    recent_video_age_days: list[Annotated[float, Field(ge=0, le=36_500)]] = Field([], max_length=50)
    caption: bool = False
    hd: bool = True
    language: str | None = Field(None, max_length=16, examples=["en"])
    is_short: bool | None = Field(None, description="Omit to guess from duration")
    days_since_last_upload: float | None = Field(
        None, ge=0, le=36_500, description="Omit to work out from recent_video_age_days"
    )
    thumbnail_base64: str | None = Field(
        None,
        max_length=MAX_THUMBNAIL_BYTES * 4 // 3 + 4,
        description="JPEG/PNG/WebP thumbnail, base64, at most 2 MB",
    )

    @model_validator(mode="after")
    def _ages_match_views(self) -> Video:
        # each age belongs to the upload with the same position; with the lists out of step,
        # uploads after the video (or the video itself) couldn't be left out of its history
        if self.recent_video_age_days and len(self.recent_video_age_days) != len(
            self.recent_video_views
        ):
            raise ValueError("recent_video_age_days must have one age per recent_video_views entry")
        return self

    @field_validator("published_at")
    @classmethod
    def _plausible_date(cls, value: datetime | None) -> datetime | None:
        # far-off dates overflow when the video's age is added to them
        if value is not None and not 2005 <= value.year <= 2100:
            raise ValueError("published_at must be between 2005 and 2100")
        return value

    def to_input(self, thumbnail_path: str | None = None) -> VideoInput:
        fields = self.model_dump(exclude={"thumbnail_base64"})
        return VideoInput(**fields, thumbnail_path=thumbnail_path)


class CompareRequest(BaseModel):
    video: Video
    titles: list[Annotated[str, Field(min_length=1, max_length=300)]] = Field(
        ..., min_length=1, max_length=50
    )


class TrackRequest(BaseModel):
    video: Video
    observed_views: float = Field(..., ge=0, le=1e12, examples=[12000])
    observed_hours: float = Field(
        ..., ge=1, le=24 * 365 * 20, examples=[24],
        description="At least 1: the model's ages start at an hour",
    )  # fmt: skip


class PublishTimesRequest(BaseModel):
    video: Video
    timezone: str = Field("UTC", max_length=64, examples=["America/New_York"])


class SuggestRequest(BaseModel):
    video: Video
    use_llm: bool = Field(False, description="Also ask Claude for ideas (paid API call)")
    extra: list[Annotated[str, Field(min_length=1, max_length=300)]] = Field([], max_length=20)


class PlanRequest(BaseModel):
    video: Video
    alt_titles: list[Annotated[str, Field(min_length=1, max_length=300)]] = Field([], max_length=20)
    alt_thumbnails_base64: list[
        Annotated[str, Field(max_length=MAX_THUMBNAIL_BYTES * 4 // 3 + 4)]
    ] = Field([], max_length=5, description="Alternative thumbnails to rank, base64")
    timezone: str = Field("UTC", max_length=64, examples=["America/New_York"])
    use_llm: bool = Field(False, description="Also ask Claude for title ideas (paid API call)")


_PNG_MODES = {"1", "L", "LA", "I", "I;16", "P", "RGB", "RGBA"}  # what PNG stores as is


def _decode_image(b64: str) -> bytes:
    try:
        data = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(422, "thumbnail_base64 is not valid base64") from exc
    if len(data) > MAX_THUMBNAIL_BYTES:
        raise HTTPException(413, "thumbnail is larger than 2 MB")
    from PIL import Image

    try:
        # Only the documented formats: Pillow would otherwise also open EPS (decoded by
        # Ghostscript, if installed), PSD, TIFF and others, and they'd be decoded again later.
        img = Image.open(io.BytesIO(data), formats=ALLOWED_FORMATS)
    except Exception as exc:  # noqa: BLE001 - any decoder error means "not an image"
        raise HTTPException(
            422, "thumbnail_base64 is not a readable JPEG, PNG or WebP image"
        ) from exc
    with img:
        width, height = img.size  # from the header: checked before anything is decoded
        if width * height > MAX_THUMBNAIL_PIXELS:
            raise HTTPException(
                413, f"thumbnail is {width}x{height}; at most 4096x4096 is accepted"
            )
        try:
            # Decode it all now (verify() checks almost nothing in a JPEG, so a truncated one
            # used to fail later) and pass on a clean PNG of the same pixels. Transparency,
            # bit depth and the orientation tag are kept: each model's encoder reads the
            # image as it was trained to (images.DECODE_VERSION), as it reads a file.
            img.load()
            exif = img.getexif()
            if img.mode not in _PNG_MODES:  # CMYK, YCbCr...: no PNG form
                img = img.convert("RGBA" if "A" in img.mode else "RGB")
            out = io.BytesIO()
            img.save(out, format="PNG", exif=exif)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(422, "thumbnail_base64 is not a readable image") from exc
    from .images import MIN_SIDE

    if min(width, height) < MIN_SIDE:
        raise HTTPException(422, "thumbnail_base64 is too small to be a thumbnail")
    return out.getvalue()


@contextmanager
def _materialise(video: Video, extra_images: list[str] | None = None):
    """Write uploaded base64 thumbnails to temp files for the duration of a request.

    Yields the ``VideoInput`` and the paths of ``extra_images`` (alternative thumbnails).
    """
    images = [video.thumbnail_base64, *(extra_images or [])]
    decoded = [_decode_image(b) if b else None for b in images]
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for i, data in enumerate(decoded):
            if data is None:
                paths.append(None)
                continue
            path = Path(tmp) / f"thumbnail-{i}"
            path.write_bytes(data)
            paths.append(str(path))
        yield video.to_input(paths[0]), paths[1:]


def _check_timezone(name: str) -> None:
    """422 for a name zoneinfo can't use: unknown names raise ZoneInfoNotFoundError, malformed
    ones ("", "../x", absolute paths) a plain ValueError."""
    from zoneinfo import ZoneInfo

    try:
        ZoneInfo(name)
    except Exception as exc:  # noqa: BLE001 - any failure means "not a usable timezone"
        raise HTTPException(422, f"unknown timezone {name!r}") from exc


def _records(df) -> list[dict]:
    """Rows as dicts, with NaN and infinity as null: JSON has neither (a ratio of two zero
    predictions, say, would otherwise turn the whole response into a 500)."""
    import math

    return [
        {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in row.items()}
        for row in df.to_dict(orient="records")
    ]


def create_app(
    model_path: str | Path | None = None,
    *,
    api_key: str | None = None,
    cors_origins: list[str] | None = None,
    allow_llm: bool | None = None,
    docs: bool | None = None,
) -> FastAPI:
    model_path = Path(model_path or os.environ.get("YTVIEWS_MODEL", "models/latest"))
    api_key = api_key if api_key is not None else os.environ.get("YTVIEWS_API_KEY") or None
    if cors_origins is None:
        raw = os.environ.get("YTVIEWS_CORS_ORIGINS", "")
        cors_origins = [o.strip() for o in raw.split(",") if o.strip()]
    if allow_llm is None:
        allow_llm = os.environ.get("YTVIEWS_ALLOW_LLM", "").lower() in ("1", "true", "yes")
    if docs is None:
        docs = os.environ.get("YTVIEWS_API_DOCS", "1").lower() not in ("0", "false", "no")

    header = APIKeyHeader(name="X-API-Key", auto_error=False)

    def require_key(given: str | None = Security(header)) -> None:
        if api_key and not (given and hmac.compare_digest(given.encode(), api_key.encode())):
            raise HTTPException(401, "missing or wrong X-API-Key header")

    api = FastAPI(
        default_response_class=_strict_json_class(),
        title="ytviews",
        version=__version__,
        description="Predict YouTube views (with uncertainty) before you publish.",
        **({} if docs else {"docs_url": None, "redoc_url": None, "openapi_url": None}),
    )
    protected = [Depends(require_key)]
    api.add_middleware(_BodyLimit, limit=MAX_BODY_BYTES)

    @api.exception_handler(RequestValidationError)
    async def _invalid(request, exc):
        # The default handler echoes each bad input back; a JSON Infinity or NaN (which the
        # parser accepts) can't be written as JSON, so the 422 became a 500
        detail = _json_safe(jsonable_encoder(exc.errors()))
        return JSONResponse(status_code=422, content={"detail": detail})

    @api.middleware("http")
    async def _no_caching(request, call_next):  # see cache.request
        from . import cache

        with cache.request():
            return await call_next(request)

    if cors_origins:
        from fastapi.middleware.cors import CORSMiddleware

        api.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type", "X-API-Key"],
        )
    # "p": the loaded Predictor, "stamp": its files' fingerprint, "failed": a fingerprint that
    # didn't load, "pending"/"pending_since": new files being watched until they settle
    state: dict[str, Any] = {}
    lock = threading.Lock()

    def no_model(exc: Exception) -> str:
        """The 503 message (the exception names server paths; those aren't sent)."""
        if isinstance(exc, FileNotFoundError):
            if (Path(model_path) / "meta.json").exists():  # trained, but a file this needs is not
                return ("The model is incomplete for this server: if it serves with ONNX "
                        "(YTVIEWS_BACKEND=onnx), run `ytviews export-onnx` on it first; "
                        "otherwise retrain it with `ytviews train`.")  # fmt: skip
            return "No trained model is available; train one with `ytviews train`."
        return (
            "The model was trained by an older ytviews version with different features; "
            "retrain it with `ytviews train` or `ytviews update`."
        )

    def unchanged(stamp: str) -> bool:
        return stamp in (state.get("stamp"), state.get("failed"))

    def predictor() -> Predictor:
        """The model, reloaded when its files change, so one retrained in place (`ytviews
        update`) is served without a restart. While a working model is loaded, requests never
        wait: it answers while new files are still changing, while another request loads them,
        and if they don't load."""
        stamp = model_stamp(model_path)
        cached = state.get("p")
        unavailable = state.get("unavailable")  # read once: another thread may clear it
        if cached is None and unavailable and unavailable[0] == stamp:
            # missing or outdated, and unchanged since: no reload. A new exception each time:
            # re-raising one object would chain every request's frames onto its traceback.
            raise HTTPException(503, unavailable[1])
        if cached is not None:
            if unchanged(stamp):
                return cached
            now = time.monotonic()
            if state.get("pending") != stamp:  # new files: wait until they stay the same...
                age = model_files_age(model_path)
                # ...unless they were finished a while ago (a retrain overnight, before this
                # request). Not if files went missing (deleting one doesn't touch the others'
                # times, so a save or swap may be under way), nor for times in the future (clock
                # skew); the margin covers file systems that store whole or even seconds.
                lost = any(
                    old != "-" and new == "-"
                    for old, new in zip(state["stamp"].split("."), stamp.split("."), strict=True)
                )
                settled = not lost and age is not None and age >= RELOAD_SETTLE_S + 2
                state.update(pending=stamp, pending_since=now - RELOAD_SETTLE_S * settled)
                if not settled:
                    return cached
            if now - state["pending_since"] < RELOAD_SETTLE_S:
                return cached
            if not lock.acquire(blocking=False):
                return cached  # another request is loading them
        else:
            lock.acquire()  # nothing to serve yet: wait for the first load
        try:
            stamp = model_stamp(model_path)  # re-read: the files may have changed meanwhile
            cached = state.get("p")
            unavailable = state.get("unavailable")  # a request ahead of this one just failed
            if cached is None and unavailable and unavailable[0] == stamp:
                raise HTTPException(503, unavailable[1])
            if cached is not None and unchanged(stamp):
                return cached
            if cached is not None and stamp != state.get("pending"):  # changed again
                state.update(pending=stamp, pending_since=time.monotonic())
                return cached
            try:
                loaded = Predictor.load(model_path)
                if loaded.features.outdated:
                    raise OutdatedModelError("model uses an older feature set")
            except Exception as exc:  # noqa: BLE001
                if cached is None:
                    if isinstance(exc, FileNotFoundError | OutdatedModelError) or (
                        is_incompatible_save(exc)  # saved by a ytviews whose classes changed
                    ):
                        state["unavailable"] = (stamp, no_model(exc))
                    else:  # a missing runtime, a damaged file...: not reloaded per request
                        log.exception("The model at %s could not be loaded", model_path)
                        state["unavailable"] = (stamp, "The model could not be loaded; see the "
                                                       "server log.")  # fmt: skip
                    raise HTTPException(503, state["unavailable"][1]) from exc
                if state.get("failed") != stamp:
                    log.warning("Model files changed but didn't load (%s); still serving the "
                                "previous model until they change again", exc)  # fmt: skip
                state["failed"] = stamp
                return cached
            if model_stamp(model_path) != stamp:  # changed during the load: may be a mix
                if cached is not None:
                    return cached  # the next request sees the new files and waits for them
                return loaded  # nothing better to serve; not kept, so it's reloaded next time
            state.update(p=loaded, stamp=stamp, failed=None, pending=None, unavailable=None)
            return loaded
        finally:
            lock.release()

    @api.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__}

    @api.get("/model", dependencies=protected)
    def model_info() -> dict:
        meta = predictor().meta
        keys = ("version", "created_at", "target", "split", "text_encoder", "image_encoder",
                "dataset",
                "metrics", "importance")  # fmt: skip
        return {k: meta.get(k, "views" if k == "target" else None) for k in keys}

    @api.post("/predict", dependencies=protected)
    def predict(video: Video) -> dict:
        p = predictor()
        with _materialise(video) as (v, _):
            pred = p.predict(v)[0]
            traj = p.trajectory(v)
        return {"prediction": pred.as_dict(), "trajectory": _records(traj)}

    @api.post("/compare", dependencies=protected)
    def compare(req: CompareRequest) -> dict:
        p = predictor()
        with _materialise(req.video) as (v, _):
            return {"ranking": _records(p.compare_titles(v, req.titles))}

    @api.post("/explain", dependencies=protected)
    def explain(video: Video) -> dict:
        p = predictor()
        with _materialise(video) as (v, _):
            ex = p.explain(v)
        return {
            "baseline_views": ex.baseline_views,
            "predicted_views": ex.predicted_views,
            "effects": _records(ex.effects),
        }

    @api.post("/suggest", dependencies=protected)
    def suggest(req: SuggestRequest) -> dict:
        from .suggest import suggest_titles

        if req.use_llm and not allow_llm:
            raise HTTPException(
                403, "Claude suggestions are disabled on this server (set YTVIEWS_ALLOW_LLM=1)"
            )
        p = predictor()
        with _materialise(req.video) as (v, _):
            ranked = suggest_titles(p, v, use_llm=req.use_llm, extra=req.extra)
        return {"ranking": _records(ranked)}

    @api.post("/track", dependencies=protected)
    def track(req: TrackRequest) -> dict:
        p = predictor()
        if p.target != "views":
            raise HTTPException(422, f"/track needs a views model; this model predicts {p.target}")
        with _materialise(req.video) as (v, _):
            try:
                nc = p.track(v, req.observed_views, req.observed_hours / 24)
            except ValueError as exc:  # e.g. a published_at after the views were counted
                raise HTTPException(422, str(exc)) from exc
        return {
            "expected_views_so_far": nc.expected_views,
            "vs_expected": nc.vs_expected,
            "calibrated": nc.calibrated,
            "forecast": _records(nc.forecast),
            "notes": list(nc.notes),
        }

    @api.post("/publish-times", dependencies=protected)
    def publish_times(req: PublishTimesRequest) -> dict:
        from zoneinfo import ZoneInfoNotFoundError

        _check_timezone(req.timezone)
        p = predictor()
        with _materialise(req.video) as (v, _):
            try:
                grid = p.publish_times(v, req.timezone)
            except ZoneInfoNotFoundError as exc:
                raise HTTPException(422, f"unknown timezone {req.timezone!r}") from exc
        return {"slots": _records(grid)}

    @api.post("/thumbnail-tips", dependencies=protected)
    def thumbnail_tips(video: Video) -> dict:
        """Rank simple edits of the uploaded thumbnail; returns the best edit as base64 too."""
        from .planner import thumbnail_tips as tips

        if not video.thumbnail_base64:
            raise HTTPException(422, "thumbnail_base64 is required")
        p = predictor()
        if not p.features.uses_thumbnails:
            raise HTTPException(422, "this model was trained without thumbnails")
        with _materialise(video) as (v, _), tempfile.TemporaryDirectory() as tmp:
            ranked = tips(p, v, v.thumbnail_path, tmp)
            best = ranked.iloc[0]
            image = None
            if best["edit"] != "original":
                image = base64.b64encode(Path(best["thumbnail"]).read_bytes()).decode()
        rows = ranked.drop(columns="thumbnail")
        return {"ranking": _records(rows), "best_edit": best["edit"], "best_image_base64": image}

    @api.post("/plan", dependencies=protected)
    def plan(req: PlanRequest) -> dict:
        from zoneinfo import ZoneInfoNotFoundError

        from .planner import make_plan

        if req.use_llm and not allow_llm:
            raise HTTPException(
                403, "Claude suggestions are disabled on this server (set YTVIEWS_ALLOW_LLM=1)"
            )
        _check_timezone(req.timezone)
        p = predictor()
        with _materialise(req.video, req.alt_thumbnails_base64) as (v, alts):
            try:
                result = make_plan(
                    p, v, extra_titles=req.alt_titles, thumbnails=alts,
                    timezone_name=req.timezone, use_llm=req.use_llm,
                )  # fmt: skip
            except ZoneInfoNotFoundError as exc:
                raise HTTPException(422, f"unknown timezone {req.timezone!r}") from exc
            # Temp file paths mean nothing to the caller: name thumbnails by their position.
            names = {a: f"alt {i}" for i, a in enumerate(alts, 1) if a}
            if v.thumbnail_path:  # no upload: no thumbnail, not one called "draft"
                names[v.thumbnail_path] = "draft"
            out = result.to_dict()
            # only the thumbnail itself is renamed, not text in a title that looks like a path
            out["changes"] = result.changes(names)
        for key in ("draft", "best"):
            out[key]["thumbnail"] = names.get(out[key].pop("thumbnail_path"))
        for row in out["thumbnails"] or []:
            row["thumbnail"] = names.get(row["thumbnail"], row["thumbnail"])
        return out

    return api


def _null_safe(x: Any) -> Any:
    """``x`` with non-finite floats as null: strict JSON has no Infinity or NaN."""
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: _null_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_null_safe(v) for v in x]
    return x


def _strict_json_class():
    from fastapi.responses import JSONResponse

    class StrictJSON(JSONResponse):
        """A NaN or infinity anywhere in a response (a model's stored metrics, an overflowing
        prediction) is null, not a 500 from json.dumps(allow_nan=False)."""

        def render(self, content: Any) -> bytes:
            return super().render(_null_safe(content))

    return StrictJSON


class _BodyLimit:
    """Refuses a request body over ``limit`` bytes with 413, before it is read and parsed
    (and before the API key is checked): field limits only apply once it is all in memory."""

    def __init__(self, app, limit: int) -> None:
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = dict(scope.get("headers") or [])
        length = headers.get(b"content-length")
        if length is not None and length.isdigit() and int(length) > self.limit:
            return await _too_large(send, self.limit)
        seen = 0

        async def counted():
            nonlocal seen
            message = await receive()
            seen += len(message.get("body", b""))
            if seen > self.limit:
                raise _TooLarge
            return message

        try:
            await self.app(scope, counted, send)
        except _TooLarge:
            await _too_large(send, self.limit)


class _TooLarge(Exception):
    pass


async def _too_large(send, limit: int) -> None:
    body = json.dumps({"detail": f"request body over {limit:,} bytes"}).encode()
    await send({"type": "http.response.start", "status": 413,
                "headers": [(b"content-type", b"application/json"),
                            (b"content-length", str(len(body)).encode())]})  # fmt: skip
    await send({"type": "http.response.body", "body": body})


def _json_safe(x: Any) -> Any:
    """``x`` with non-finite floats written as text (JSON has no Infinity or NaN)."""
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    return x


app = create_app()
