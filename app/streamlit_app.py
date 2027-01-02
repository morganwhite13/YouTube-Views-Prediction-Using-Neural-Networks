"""Web UI for ytviews.  Run with:  streamlit run app/streamlit_app.py"""

from __future__ import annotations

import math
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

from ytviews.cache import enter_request
from ytviews.categories import CATEGORY_NAMES
from ytviews.drafts import (
    delete_draft,
    load_drafts,
    parse_view_counts,
    range_sentence,
    save_draft,
)
from ytviews.evaluate import OURS_NAME
from ytviews.nowcast import TrackInputError
from ytviews.predictor import Predictor, VideoInput, model_files_age, model_stamp

st.set_page_config(page_title="ytviews - YouTube view predictor", page_icon="📈", layout="wide")
# Everything here is someone's draft: nothing is kept in the on-disk caches (embeddings, OCR)
# or the in-memory image statistics, as for an API request.
enter_request()


def fmt(n: float) -> str:
    if n is None or not math.isfinite(n):
        return "—"  # not "nan" or "infB"
    n = max(n, 0.0)  # a count is never negative ("-0 likes")
    for unit, div in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if n >= div:
            return f"{n / div:.1f}{unit}"
    return f"{n:.0f}"


def _model_key(path: str) -> str:
    """The model path plus its files' fingerprint, so a model retrained in place
    (`ytviews update`, `train --out` the same folder) is reloaded instead of served stale.

    As the API does: new files are used once they have stayed the same for a moment (a save
    or swap in progress is a mix of old and new files, or briefly no folder); until then the
    last key that loaded keeps being served.
    """
    key = f"{path}::{model_stamp(path)}"
    good = _last_good().get(path, (None, None))[0]
    if good is None or key == good:
        return key
    if _held_back(path, key):
        return good  # these files just failed to load: not tried again on every rerun
    age = model_files_age(path)
    if age is None or age < RELOAD_SETTLE_S:
        return good
    return key


@st.cache_resource
def _last_good() -> dict[str, tuple[str, Predictor]]:
    """Per model path, the last key that loaded and its model, kept as loaded rather than
    reloaded by key (shared by every session of this server). Reloading it could read files
    that have changed since, and keep that mix under the good key."""
    return {}


@st.cache_resource
def _failed_loads() -> dict[str, tuple[str, float]]:
    """Per model path, the key whose files last failed to load (or changed while loading),
    and the time before which they aren't tried again (as the API's)."""
    return {}


def _held_back(path: str, key: str) -> bool:
    failed = _failed_loads().get(path)
    return bool(failed) and failed[0] == key and time.monotonic() < failed[1]


# A few entries: sessions may use different model folders; old versions of one get evicted.
@st.cache_resource(max_entries=3)
def _load_model(key: str) -> Predictor:
    return Predictor.load(key.split("::")[0])


def load_model(key: str) -> Predictor:
    path = key.split("::")[0]
    good = _last_good().get(path)
    if good is not None and (good[0] == key or _held_back(path, key)):
        return good[1]  # (each rerun asks for the model several times)
    try:
        p = _load_model(key)
    except Exception:
        if good is not None:  # the new files don't load: keep the old model
            _failed_loads()[path] = (key, time.monotonic() + RETRY_FAILED_S)
            return good[1]
        raise
    if f"{path}::{model_stamp(path)}" != key and good is not None:
        _load_model.clear(key)  # changed during the load: may be a mix, not kept
        _failed_loads()[path] = (key, time.monotonic() + RELOAD_SETTLE_S)
        return good[1]
    _last_good()[path] = (key, p)
    _failed_loads().pop(path, None)
    return p


def _key(video: VideoInput) -> str:
    return video.to_json()


def _md(text: str) -> str:
    """Text shown through Markdown as typed: "$1 vs $10,000" isn't LaTeX, "*" isn't bold."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!$|<>~])", r"\\\1", text)


def _on(name: str) -> bool:
    return os.environ.get(name, "").lower() in ("1", "true", "yes")


# A shared server: YTVIEWS_MODEL fixed for every visitor (see the sidebar).
SHARED = "YTVIEWS_MODEL" in os.environ
# Claude suggestions cost money per call: off unless the server allows them. The app has no
# access control (the API needs YTVIEWS_API_KEY for them), so on a shared server the app
# needs its own opt-in, and runs a few at once.
ALLOW_LLM = _on("YTVIEWS_ALLOW_LLM") and (not SHARED or _on("YTVIEWS_APP_ALLOW_LLM"))
LLM_CONCURRENCY = 2
RELOAD_SETTLE_S = 2.0
RETRY_FAILED_S = 60.0  # new model files that didn't load are tried again after this long
# The API's limits, so one visitor can't make a shared server encode unbounded input
MAX_UPLOADS = 5  # thumbnails per uploader (the API's /plan takes 5)
MAX_TITLES = 50  # candidate titles to compare (the API's /compare)
MAX_PLAN_TITLES = 20  # alternative titles for a plan (the API's /plan)
MAX_RECENT = 50  # recent uploads' views
TITLE_CHARS, DESCRIPTION_CHARS = 300, 10_000
TEMP_MAX_AGE_S = 2 * 86_400  # a session's upload folder or drafts file untouched this long


@st.cache_resource
def _llm_slots() -> threading.BoundedSemaphore:
    return threading.BoundedSemaphore(LLM_CONCURRENCY)


@contextmanager
def llm_slot(used: bool):
    """Yields False when Claude is asked for and every slot is busy."""
    if not used:
        yield True
        return
    slots = _llm_slots()
    if not slots.acquire(blocking=False):
        yield False
        return
    try:
        yield True
    finally:
        slots.release()


def _drafts_path() -> Path | None:
    """On a shared server each visitor's drafts are their own (unless YTVIEWS_SHARED_DRAFTS
    says the server has one user): a file for this browser session."""
    if not SHARED or _on("YTVIEWS_SHARED_DRAFTS"):
        return None  # $YTVIEWS_DRAFTS or ~/.ytviews/drafts.json
    sid = st.session_state.setdefault("_drafts_session", uuid.uuid4().hex)
    return Path(tempfile.gettempdir()) / f"ytviews-drafts-{sid}.json"


@st.cache_resource(ttl=3600)
def _sweep_temp() -> int:
    """Remove the upload folders and drafts files of sessions gone quiet (at most hourly).
    Each visit gets its own, and a reload starts a new session: nothing else removes them."""
    removed, now = 0, time.time()
    tmp = Path(tempfile.gettempdir())
    for old in [*tmp.glob("ytviews_app_*"), *tmp.glob("ytviews-drafts-*.json")]:
        try:
            if now - old.stat().st_mtime < TEMP_MAX_AGE_S:
                continue
            if old.is_dir():
                shutil.rmtree(old)
            else:
                old.unlink()
            removed += 1
        except OSError:
            continue  # in use, or already gone
    return removed


def _capped(items: list, limit: int, what: str) -> list:
    if len(items) > limit:
        st.warning(f"Only the first {limit} {what} are used ({len(items)} given).")
    return items[:limit]


@st.cache_data(show_spinner=False, max_entries=512, ttl=600)
def run(model_key: str, method: str, video_key: str, *args):
    """Cached model call: changing one control only recomputes what depends on it."""
    video = VideoInput.from_json(video_key)
    return getattr(load_model(model_key), method)(video, *args)


# Form fields saved in a draft: widget key -> default value.
DRAFT_FIELDS = {
    "title": "I Survived 100 Days in Minecraft", "description": "", "tags": "",
    "category": "20", "minutes": 12.0, "days": 7, "subscribers": 100_000, "recent": "",
    "video_count": 0,
}  # fmt: skip
for _k, _v in DRAFT_FIELDS.items():
    st.session_state.setdefault(_k, _v)


# Widget bounds a draft must respect (an out-of-range value makes the widget raise).
DRAFT_BOUNDS = {"minutes": (0.0, None), "days": (1, 365), "subscribers": (0, None),
                "video_count": (0, None)}  # fmt: skip


def _draft_value(k: str, value, default):
    try:
        v = type(default)(value)
    except (TypeError, ValueError, OverflowError):
        return default
    lo, hi = DRAFT_BOUNDS.get(k, (None, None))
    if isinstance(v, float) and not math.isfinite(v):  # NaN, inf: the widget would raise
        return default
    if (
        isinstance(v, int | float) and abs(v) > 2**53 - 1
    ):  # beyond what the browser's number widget can hold
        return default
    if lo is not None and v < lo or hi is not None and v > hi:
        return default
    return v


def _load_draft(name: str) -> None:
    """Fill the form from a saved draft (runs before the widgets are drawn).

    Fields the draft lacks go back to their defaults, so nothing from the previous form is
    mixed in; values outside a widget's bounds (a hand-edited file) fall back the same way.
    """
    saved = load_drafts(_drafts_path())  # {} if the file can't be read right now
    if name not in saved:  # deleted meanwhile, or unreadable: keep the form as it is
        st.session_state["draft_error"] = (
            f"Couldn't load \"{name}\": it was deleted, or the drafts file can't be read "
            "right now. The form is unchanged."
        )
        return
    fields = saved[name]
    for k, default in DRAFT_FIELDS.items():
        st.session_state[k] = _draft_value(k, fields[k], default) if k in fields else default


def _draft_fields() -> dict:
    return {k: st.session_state.get(k, v) for k, v in DRAFT_FIELDS.items()}


with st.sidebar:
    st.header("Model")
    # Loading a model unpickles its files (which runs code): on a server (YTVIEWS_MODEL set)
    # visitors can't point it at another folder unless YTVIEWS_ALLOW_MODEL_PATH allows it.
    fixed_model = "YTVIEWS_MODEL" in os.environ and os.environ.get(
        "YTVIEWS_ALLOW_MODEL_PATH", ""
    ).lower() not in ("1", "true", "yes")
    model_path = st.text_input(
        "Model directory", os.environ.get("YTVIEWS_MODEL", "models/latest"), disabled=fixed_model
    )
    if fixed_model:
        model_path = os.environ["YTVIEWS_MODEL"]
    try:
        model_key = _model_key(model_path)
        predictor = load_model(model_key)
    except Exception as exc:  # noqa: BLE001 - a bad backend setting, missing onnxruntime, ...
        from ytviews.predictor import is_incompatible_save

        if fixed_model:  # visitors: nothing about the server's paths or libraries
            print(f"ytviews app: the model at {model_path} could not be loaded: {exc!r}")
            st.error("The model isn't available right now; please try again later.")
        elif isinstance(exc, FileNotFoundError):
            st.error(str(exc))
        elif is_incompatible_save(exc):
            st.error(
                f"The model in {model_path} was saved by an incompatible ytviews version. "
                "Retrain it with `ytviews train` or `ytviews update`."
            )
        else:
            st.error(
                f"Could not load the model in {model_path} ({type(exc).__name__}: {exc}). If "
                "it is being retrained right now, reload the page in a minute."
            )
        st.stop()
    if predictor.features.outdated:  # every prediction would fail with a traceback
        st.error(
            "This model was trained by an older ytviews version with different features. "
            "Retrain it with `ytviews train` or `ytviews update`."
        )
        st.stop()
    meta = predictor.meta
    ds = meta.get("dataset", {})
    st.caption(
        f"Trained on {ds.get('videos', '?')} videos from {ds.get('channels', '?')} channels "
        f"· text encoder `{meta.get('text_encoder')}`"
    )
    ours = meta.get("metrics", {}).get(OURS_NAME)
    if ours:
        st.metric("Typical error (test set)", f"{ours['median_factor_error']:.2f}x")
        st.metric("Within 2x of actual", f"{ours['within_2x']:.0%}")

    st.header("Your channel")
    subscribers = st.number_input(
        "Subscribers", min_value=0, step=1_000, key="subscribers",
        help="0 means not given: the model assumes a typical channel. A brand-new channel: 1.",
    )  # fmt: skip
    recent_raw = st.text_area(
        "Views of your recent uploads (optional, one per line or comma-separated)",
        help="The single most useful input: how your last ~10 videos did.",
        key="recent",
    )
    recent, ignored = parse_view_counts(recent_raw)
    recent = _capped(recent, MAX_RECENT, "recent uploads")
    for x in ignored:
        st.warning(f"Ignored {x!r}: not a view count.")
    if recent:  # say how it was read: "12,345" is one number, not 12 and 345
        st.caption(f"Read {len(recent)} uploads, median {fmt(float(pd.Series(recent).median()))}.")
    video_count = st.number_input(
        "Total videos on channel (optional)", min_value=0, key="video_count"
    )

    st.header("Drafts")
    saved = load_drafts(_drafts_path())
    if saved:
        pick = st.selectbox("Saved drafts", list(saved), key="draft_pick")
        d1, d2 = st.columns(2)
        d1.button("Load", on_click=_load_draft, args=(pick,), width="stretch")
        if d2.button("Delete", width="stretch"):
            try:
                delete_draft(pick, _drafts_path())
            except (OSError, ValueError) as exc:  # unreadable, corrupt, read-only, locked
                st.error(f"Couldn't delete the draft: {exc}")
            else:
                st.rerun()
    if st.session_state.get("draft_error"):
        st.error(st.session_state.pop("draft_error"))
    draft_name = st.text_input("Save the form as", placeholder="defaults to the title")
    if st.button("Save draft", width="stretch"):
        try:
            name = save_draft(draft_name, _draft_fields(), _drafts_path())
        except (OSError, ValueError) as exc:  # DraftsUnreadable, or a read-only/full disk
            st.error(f"Couldn't save the draft: {exc}")
        else:
            st.toast(f'Saved "{_md(name)}"')
            st.rerun()

st.title("📈 How many views will this video get?")

cats = list(CATEGORY_NAMES)
col1, col2 = st.columns([2, 1])
with col1:
    title = st.text_input("Title", key="title", max_chars=TITLE_CHARS)
    description = st.text_area(
        "Description", height=100, key="description", max_chars=DESCRIPTION_CHARS
    )
    tags = st.text_input("Tags (comma-separated)", key="tags")
with col2:
    if st.session_state["category"] not in cats:
        st.session_state["category"] = "20"
    category = st.selectbox(
        "Category", cats, format_func=lambda c: CATEGORY_NAMES[c], key="category"
    )
    minutes = st.number_input("Length (minutes)", min_value=0.0, step=0.5, key="minutes")
    days = st.slider("Views after N days", 1, 365, key="days")
    thumb_file = st.file_uploader("Thumbnail (optional)", type=["jpg", "jpeg", "png", "webp"])

_sweep_temp()
# temp file -> the name the user uploaded it as, for plans and reports
UPLOAD_NAMES: dict[str, str] = st.session_state.setdefault("upload_names", {})


def _upload_dir() -> Path:
    """This session's own folder for uploads (private: mkdtemp makes it 0700)."""
    folder = st.session_state.get("upload_dir")
    if not folder or not Path(folder).is_dir():
        folder = st.session_state["upload_dir"] = tempfile.mkdtemp(prefix="ytviews_app_")
    return Path(folder)


def _store_upload(f, prefix: str) -> str | None:
    """An uploaded thumbnail checked as the API checks it (JPEG, PNG or WebP only, at most
    2 MB and 4096x4096, decoded in full) and saved once, as a clean PNG, in this session's
    folder; None (with a message) if it is refused. An unreadable upload would otherwise be
    scored as no thumbnail, or crash the edits."""
    from ytviews.images import UploadError, clean_upload

    path = _upload_dir() / f"{prefix}_{f.file_id}.png"
    if not path.exists():  # written once per upload, not on every rerun
        try:
            path.write_bytes(clean_upload(f.getvalue()))
        except UploadError as exc:
            st.error(f"{f.name}: {exc}; it was left out.")
            return None
    UPLOAD_NAMES[str(path)] = f.name
    return str(path)


thumb_path = None
if thumb_file is not None:
    stored = _store_upload(thumb_file, "thumb")
    if stored:
        thumb_path = Path(stored)
        with col2:
            st.image(thumb_file, width=200)

base = VideoInput(
    title=title,
    description=description,
    tags=[t.strip() for t in tags.split(",") if t.strip()],
    category_id=category,
    duration_s=minutes * 60 if minutes else None,
    age_days=float(days),
    # kept as typed (a plan records it); the model reads 0 as "not given" and assumes a
    # typical channel, which the field's help says
    subscribers=float(subscribers),
    # one "now" per hour, in the cache key: cached results don't outlive the hour they're
    # for, and every tab's numbers are for the same publish time
    as_of=datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0),
    channel_video_count=float(video_count) or None,
    recent_video_views=recent,
    thumbnail_path=str(thumb_path) if thumb_path else None,
)

unit = predictor.target  # views, or likes / comments for an engagement model
held_out_coverage = (ours or {}).get("interval_coverage")


def explain_range(pred, horizon: float | None = None) -> None:
    """``horizon``: the days ``pred`` is for when not the form's (a plan made earlier)."""
    st.markdown(
        range_sentence(
            fmt(pred.low),
            fmt(pred.high),
            days if horizon is None else horizon,
            unit,
            held_out_coverage,
            nominal=pred.coverage,
        )  # fmt: skip
    )


ZONES = ["UTC", "America/New_York", "America/Chicago", "America/Los_Angeles",
         "Europe/London", "Europe/Berlin", "Asia/Kolkata", "Asia/Tokyo",
         "Australia/Sydney"]  # fmt: skip


def _save_uploads(files, prefix: str) -> list[str]:
    return [p for f in files or [] if (p := _store_upload(f, prefix))]


plan_tab, predict_tab, compare_tab, suggest_tab, time_tab, report_tab = st.tabs(
    ["Plan", "Prediction", "Compare", "Title ideas", "Best time", "Model report"]
)

with plan_tab:
    from ytviews.planner import make_plan, plan_html

    st.write(
        "One pass over everything: ranks title ideas, your thumbnails and every publish slot in "
        "the coming week, then predicts the best combination together."
    )
    pc1, pc2 = st.columns(2)
    with pc1:
        plan_titles = st.text_area("Your alternative titles (optional, one per line)", key="pt")
        plan_zone = st.selectbox("Your timezone", ZONES, index=1, key="plan_zone")
    with pc2:
        plan_thumbs = (
            st.file_uploader(
                "Alternative thumbnails (optional)",
                type=["jpg", "jpeg", "png", "webp"],
                accept_multiple_files=True,
                key="plan_thumbs",
            )
            if predictor.features.uses_thumbnails
            else []
        )
        plan_llm = ALLOW_LLM and st.toggle(
            "Also ask Claude for titles",
            value=False,
            key="plan_llm",
            help="Needs ANTHROPIC_API_KEY on the server; a paid API call.",
        )
    # everything the plan depends on: a different model, timezone, titles or thumbnails
    # make the shown plan stale, not only the form
    plan_thumbs = _capped(list(plan_thumbs or []), MAX_UPLOADS, "thumbnails")
    plan_inputs = (model_key, _key(base), plan_zone, plan_titles, plan_llm,
                   tuple(f.file_id for f in plan_thumbs or []))  # fmt: skip
    if st.button("Make a plan", type="primary"):
        with (
            st.spinner("Trying titles, thumbnails and publish times..."),
            llm_slot(plan_llm) as free,
        ):
            if free:
                st.session_state["plan"] = make_plan(
                    predictor, base,
                    extra_titles=_capped([t.strip()[:TITLE_CHARS] for t in
                                          plan_titles.splitlines() if t.strip()],
                                         MAX_PLAN_TITLES, "alternative titles"),
                    thumbnails=_save_uploads(plan_thumbs, "ytviews_plan"),
                    timezone_name=plan_zone, use_llm=plan_llm,
                )  # fmt: skip
                st.session_state["plan_for"] = plan_inputs
            else:
                st.warning("Claude is busy with other visitors' requests; try again shortly.")
    plan = st.session_state.get("plan")
    stale = plan is not None and st.session_state.get("plan_for") != plan_inputs
    if stale:
        st.info("The form changed since this plan was made; make a new plan to update it.")
    if plan is not None:
        st.markdown("#### 1. The result")
        m1, m2, m3 = st.columns(3)
        m1.metric("Your draft", fmt(plan.draft_prediction.median))
        m2.metric("Best found", fmt(plan.best_prediction.median))
        m3.metric("Uplift", f"{plan.uplift:.2f}x")
        explain_range(plan.best_prediction, horizon=plan.best.age_days)  # not today's slider
        st.markdown("#### 2. What to change")
        st.markdown("\n".join(f"1. {_md(c)}" for c in plan.changes(names=UPLOAD_NAMES)))
        if plan.best.thumbnail_path and plan.best.thumbnail_path != plan.draft.thumbnail_path:
            st.image(plan.best.thumbnail_path, width=320)
        if not stale:  # the curve and the draft come from the current model and form
            st.markdown("#### 3. What to expect")
            growth = predictor.trajectory(plan.best).set_index("days")
            st.line_chart(growth[["low", "median", "high"]], y_label=f"cumulative {unit}",
                          x_label="days", color=["#9db9e3", "#1f4e9c", "#9db9e3"])  # fmt: skip
        st.markdown("#### 4. Keep it")
        k1, k2 = st.columns(2)
        k1.download_button(
            "Download the plan (HTML)", plan_html(plan, names=UPLOAD_NAMES),
            file_name="video-plan.html", mime="text/html", width="stretch",
        )  # fmt: skip
        if not stale and k2.button("Save the best version as a draft", width="stretch"):
            fields = _draft_fields() | {"title": plan.best.title}
            try:
                name = save_draft(plan.best.title, fields, _drafts_path(), suffix=" (plan)")
                st.toast(f'Saved "{_md(name)}"')
            except (OSError, ValueError) as exc:
                st.error(f"Couldn't save the draft: {exc}")


with predict_tab:
    key = _key(base)
    pred = run(model_key, "predict", key)[0]
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Expected {unit} after {days} days", fmt(pred.median))
    c2.metric("Pessimistic (p10)", fmt(pred.low))
    c3.metric("Optimistic (p90)", fmt(pred.high))
    explain_range(pred)
    for note in pred.notes:
        st.warning(note[0].upper() + note[1:] + ".")
    if not recent:
        st.info("Tip: add your recent uploads' views in the sidebar for a much sharper estimate.")
    traj = run(model_key, "trajectory", key).set_index("days")
    st.subheader("Expected growth")
    st.line_chart(
        traj[["low", "median", "high"]],
        y_label=f"cumulative {unit}",
        x_label="days",
        color=["#9db9e3", "#1f4e9c", "#9db9e3"],
    )
    st.subheader("Why this number?")
    ex = run(model_key, "explain", key)
    st.caption(
        f"A video with average inputs after {days} days gets about "
        f"{fmt(ex.baseline_views)} {unit}. Each factor below multiplies that; together they "
        'give this prediction. Inputs you didn\'t fill in show as "not given".'
    )
    given = ex.effects.get("given", True)
    effects = ex.effects.assign(
        effect=lambda d: d["factor"].map(lambda f: f"×{f:.2f}").where(given, "not given"),
        direction=lambda d: (
            d["log_effect"]
            .map(lambda v: "raises" if v > 0 else "lowers" if v < 0 else "no effect")
            .where(given, "not given")
        ),  # fmt: skip
    )
    st.bar_chart(effects, x="group", y="log_effect", horizontal=True, sort="-log_effect")
    st.dataframe(effects[["group", "effect", "direction"]], hide_index=True, width="stretch")

    with st.expander(
        "Already published? Forecast it from its views so far",
        expanded=False,
    ):
        if predictor.target != "views":
            st.info(f"Forecasting needs a views model; this model predicts {predictor.target}.")
        else:
            t1, t2 = st.columns(2)
            seen = t1.number_input("Views so far", min_value=0, value=10_000, step=500)
            hours = t2.number_input("Hours since publishing", min_value=1.0,
                                    max_value=36_500 * 24.0, value=24.0, step=1.0)  # fmt: skip
            # published `hours` before now, to the minute, as the CLI counts it (the form's
            # hour-rounded clock could move the publish hour, and the pace, by one)
            live = replace(base, as_of=datetime.now(timezone.utc).replace(second=0, microsecond=0))
            try:
                nc = run(model_key, "track", _key(live), float(seen), hours / 24)
            except TrackInputError as exc:  # written for the user
                nc = None
                st.error(f"Can't forecast from these numbers: {exc}")
            except (ValueError, OverflowError):  # from inside the model: not shown
                nc = None
                st.error("Can't forecast from these numbers.")
            if nc is not None:
                pace = nc.vs_expected
                st.metric(
                    "Pace vs the model's expectation",
                    f"{pace:.2f}x",
                    delta=f"expected ~{fmt(nc.expected_views)} by now",
                    delta_color="off",
                )
                if not nc.calibrated:
                    st.warning(
                        "This model has no repeat snapshots to calibrate against, so the forecast "
                        "assumes the current pace holds."
                    )
                for note in nc.notes:  # out-of-range inputs, history that includes this video
                    st.warning(note)
                st.line_chart(
                    nc.forecast.set_index("days")[["low", "median", "high"]],
                    y_label="cumulative views",
                    x_label="days",
                    color=["#9db9e3", "#1f4e9c", "#9db9e3"],
                )

with compare_tab:
    st.write("Enter alternative titles (one per line) to see which one the model prefers.")
    # seeded once and kept in session state: a default that contains the title would make
    # a new widget (and drop the user's list) every time the title changes
    st.session_state.setdefault(
        "candidates",
        "\n".join([title, "Minecraft Survival Tutorial - Part 3", "$1 vs $10,000 Minecraft Build"]),
    )
    raw = st.text_area("Candidate titles", height=140, key="candidates")
    titles = [t.strip()[:TITLE_CHARS] for t in raw.splitlines() if t.strip()]
    titles = _capped(titles, MAX_TITLES, "titles")
    if titles:
        ranked = run(model_key, "compare_titles", _key(base), titles)
        st.bar_chart(ranked, x="title", y="median", horizontal=True, sort="-median")
        st.dataframe(
            ranked.assign(
                median=ranked["median"].map(fmt),
                low=ranked["low"].map(fmt),
                high=ranked["high"].map(fmt),
                vs_best=ranked["vs_best"].map(lambda v: f"{v:.0%}" if math.isfinite(v) else "—"),
            ),
            hide_index=True,
            width="stretch",
        )

    if predictor.features.uses_thumbnails and thumb_path is not None:
        st.subheader("Improve your thumbnail")
        st.write("Tries simple edits of the thumbnail you uploaded above and ranks them.")
        if st.button("Try simple edits", key="thumb_tips"):
            from ytviews.planner import thumbnail_tips

            out_dir = _upload_dir() / f"tips_{thumb_file.file_id}"
            tips = thumbnail_tips(predictor, base, str(thumb_path), out_dir)
            best = tips.iloc[0]
            if best["edit"] != "original" and best["vs_original"] > 1.02:
                c1, c2 = st.columns(2)
                c1.image(str(thumb_path), caption="yours", width="stretch")
                c2.image(best["thumbnail"], caption=f"{best['edit']} ({best['vs_original']:.0%})",
                         width="stretch")  # fmt: skip
            else:
                st.info("None of these simple edits beats your thumbnail by more than 2%.")
            st.dataframe(
                tips.assign(median=tips["median"].map(fmt),
                            vs_original=tips["vs_original"].map("{:.0%}".format))[
                    ["edit", "median", "vs_original"]],
                hide_index=True, width="stretch",
            )  # fmt: skip
            st.caption("What the model associates with more views, not a guarantee.")

    if predictor.features.uses_thumbnails:
        st.subheader("Compare thumbnails")
        files = st.file_uploader(
            "Upload two or more thumbnails",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
            key="thumb_compare",
        )
        # only the uploads that are readable images (the others get an error from
        # _save_uploads), each with its own file
        files = _capped(list(files or []), MAX_UPLOADS, "thumbnails")
        pairs = [(p[0], f) for f in files if (p := _save_uploads([f], "ytviews_cmp"))]
        if len(pairs) >= 2:
            by_path = dict(pairs)
            # through the cache: not every thumbnail scored again on each rerun
            ranked_t = run(model_key, "compare_thumbnails", _key(base), list(by_path))
            cols = st.columns(len(pairs))
            for col, r in zip(cols, ranked_t.itertuples(), strict=False):
                col.image(by_path[r.thumbnail], width="stretch")
                col.metric(by_path[r.thumbnail].name, fmt(r.median), f"{r.vs_best:.0%} of best",
                           delta_color="off")  # fmt: skip

with suggest_tab:
    from ytviews.suggest import suggest_titles

    st.write(
        "Rewrites of your title using common YouTube patterns, ranked by the model. "
        "Check that the winner is still an honest description of the video."
    )
    use_llm = ALLOW_LLM and st.toggle(
        "Also ask Claude for ideas",
        value=False,
        help="Needs ANTHROPIC_API_KEY on the server; each click is a paid API call.",
    )
    if st.button("Suggest titles", type="primary"):
        with st.spinner("Generating and ranking titles..."), llm_slot(use_llm) as free:
            ideas = suggest_titles(predictor, base, use_llm=use_llm) if free else None
        if ideas is None:  # not st.stop(): that would leave the later tabs blank
            st.warning("Claude is busy with other visitors' requests; try again shortly.")
        else:
            st.dataframe(
                ideas.assign(
                    median=ideas["median"].map(fmt),
                    vs_best=ideas["vs_best"].map("{:.0%}".format),
                )[["title", "source", "median", "vs_best"]],
                hide_index=True,
                width="stretch",
            )

with time_tab:
    import altair as alt

    zone = st.selectbox("Your timezone", ZONES, index=1)
    grid = run(model_key, "publish_times", _key(base), zone)
    best = grid.loc[grid["median"].fillna(-1).idxmax()]
    lo, hi = grid["median"].min(), grid["median"].max()
    spread = f"{hi / lo:.2f}x" if lo > 0 and math.isfinite(hi / lo) else "—"
    st.write(
        f"Best slot: **{best['weekday']} {int(best['hour']):02d}:00** "
        f"(~{fmt(best['median'])} {predictor.target} after {days} days). Best vs worst slot: "
        f"{spread}; small differences are noise."
    )
    order = list(dict.fromkeys(grid["weekday"]))
    st.altair_chart(
        alt.Chart(grid)
        .mark_rect()
        .encode(
            x=alt.X("hour:O", title="hour"),
            y=alt.Y("weekday:N", sort=order, title=None),
            color=alt.Color("median:Q", title=predictor.target, scale=alt.Scale(scheme="blues")),
            tooltip=["weekday", "hour", alt.Tooltip("median:Q", format=",.0f")],
        ),
        width="stretch",
    )

with report_tab:
    report = Path(model_path) / "report.md"
    image = Path(model_path) / "report.png"
    if image.exists():
        st.image(str(image))
    if report.exists():
        st.markdown(report.read_text(encoding="utf-8"))
    if meta.get("importance"):
        st.bar_chart(pd.Series(meta["importance"], name="MAE increase"), horizontal=True)
