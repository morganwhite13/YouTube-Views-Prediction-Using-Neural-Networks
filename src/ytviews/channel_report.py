"""A shareable one-page report for a single channel: how its uploads did against expectations
and when its next upload should go out."""

from __future__ import annotations

import html
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .analysis import outliers, title_terms
from .categories import CATEGORY_NAMES
from .features import MIN_AGE_DAYS, SAME_UPLOAD_DAYS, add_channel_history
from .predictor import Predictor, VideoInput
from .report_html import CSS, FONTS, _fmt_views, _sup

EXTRA_CSS = """
.pills { display: flex; flex-wrap: wrap; gap: 6px; }
.pill { font: 12px/1 var(--mono); padding: 5px 8px; border-radius: 999px;
  border: 1px solid var(--rule); color: var(--muted); }
.up { color: var(--good); } .down { color: var(--warn); }
td.t { white-space: normal; min-width: 220px; text-align: left; }
.heat { display: grid; grid-template-columns: 44px repeat(24, minmax(10px, 1fr)); gap: 2px;
  font: 10px/1 var(--mono); color: var(--muted); min-width: 520px; }
.heat div { height: 18px; border-radius: 2px; }
.heat .lab { background: none; display: flex; align-items: center; height: 18px; }
.heat .hr { background: none; height: auto; text-align: center; padding-top: 4px; }
"""


def _timeline_svg(table: pd.DataFrame) -> str:
    """Actual (dots) vs expected (line) views per upload, by publish date, log scale."""
    t = table.sort_values("published_at")
    dates = pd.to_datetime(t["published_at"])
    x0, x1 = dates.min().value, max(dates.max().value, dates.min().value + 1)
    act = np.log10(t["views"].clip(lower=1).to_numpy())
    exp = np.log10(t["expected"].clip(lower=1).to_numpy())
    k0, k1 = math.floor(min(act.min(), exp.min())), math.ceil(max(act.max(), exp.max()))
    k1 = max(k1, k0 + 1)
    w, h, left, bottom, top, right = 640, 260, 52, 30, 10, 12

    def sx(v):
        return left + (v - x0) / (x1 - x0) * (w - left - right)

    def sy(v):
        return h - bottom - (v - k0) / (k1 - k0) * (h - bottom - top)

    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Views per upload '
           'against expectation" style="max-width:100%;height:auto;display:block">']  # fmt: skip
    for k in range(k0, k1 + 1):
        out.append(
            f'<line x1="{left}" y1="{sy(k):.1f}" x2="{w - right}" y2="{sy(k):.1f}" '
            f'stroke="var(--rule)"/><text x="{left - 8}" y="{sy(k) + 4:.1f}" '
            f'text-anchor="end">{_sup(k)}</text>'
        )
    for d in (dates.min(), dates.max()):
        anchor = "start" if d == dates.min() else "end"
        out.append(f'<text x="{sx(d.value):.1f}" y="{h - 8}" text-anchor="{anchor}">'
                   f"{d:%d %b %Y}</text>")  # fmt: skip
    pts = " ".join(f"{sx(d.value):.1f},{sy(e):.1f}" for d, e in zip(dates, exp, strict=True))
    out.append(f'<polyline points="{pts}" fill="none" stroke="var(--band)" stroke-width="2"/>')
    for d, a, e in zip(dates, act, exp, strict=True):
        colour = "var(--good)" if a > e else "var(--warn)"
        out.append(f'<circle cx="{sx(d.value):.1f}" cy="{sy(a):.1f}" r="3" fill="{colour}"/>')
    out.append("</svg>")
    return "".join(out)


def _text(value: Any) -> str:
    """Escaped text of a cell that may be missing (a NULL title): empty, not "nan"."""
    return "" if value is None or (isinstance(value, float) and math.isnan(value)) else (
        html.escape(str(value)))  # fmt: skip


def _ratio_cell(x: float) -> str:
    if not np.isfinite(x):  # neither a win nor a miss
        return "<td>–</td>"
    return f'<td class="{"up" if x >= 1 else "down"}">{x:.2f}×</td>'


def _mode(values: pd.Series, default: str) -> str:
    """The most common value, or ``default`` when none is known (an import without them)."""
    m = values.dropna().mode()
    return str(m.iloc[0]) if len(m) else default


def _side_table(rows: pd.DataFrame, empty: str) -> str:
    return _video_table(rows) if len(rows) else f'<p class="note">{html.escape(empty)}</p>'


def _video_table(rows: pd.DataFrame) -> str:
    body = "".join(
        f'<tr><td class="t">{_text(r.title)}</td><td>{r.published_at}</td>'
        f"<td>{_fmt_views(r.views)}</td><td>{_fmt_views(r.expected)}</td>"
        f"{_ratio_cell(r.factor)}</tr>"
        for r in rows.itertuples()
    )
    return (
        '<div class="scroll"><table><thead><tr><th>Video</th><th>Published</th><th>Views</th>'
        f"<th>Expected</th><th>vs expected</th></tr></thead><tbody>{body}</tbody></table></div>"
    )


def _heatmap(grid: pd.DataFrame) -> str:
    lo, hi = grid["median"].min(), grid["median"].max()
    hours = [f'<div class="hr">{h if h % 3 == 0 else ""}</div>' for h in range(24)]
    cells = ['<div class="lab"></div>', *hours]
    for _, day in grid.groupby("weekday_index", sort=True):
        cells.append(f'<div class="lab">{day["weekday"].iloc[0][:3]}</div>')
        # one cell per hour 0-23 whatever the day holds: a daylight-saving day has 23 or 25
        # local hours, and the grid places cells in order, so a gap or extra shifts every row
        by_hour = {r.hour: r for r in day.sort_values("hour").itertuples()}
        for h in range(24):
            r = by_hour.get(h)
            if r is None or not np.isfinite(r.median):
                cells.append("<div></div>")
                continue
            share = 0.12 + 0.88 * (r.median - lo) / (hi - lo or 1)
            cells.append(
                f'<div title="{r.weekday} {r.hour:02d}:00 ~{_fmt_views(r.median)}" '
                f'style="background: color-mix(in srgb, var(--accent) {share * 100:.0f}%, '
                f'var(--surface))"></div>'
            )
    return f'<div class="scroll"><div class="heat">{"".join(cells)}</div></div>'


def channel_at_publish(rows: pd.DataFrame) -> pd.DataFrame:
    """Each stored video's channel figures as training has them, by ``video_id``.

    ``rows``: the channel's stored rows, every snapshot. The count and average views at
    publish come from :func:`features.add_channel_history` itself (the video's own views at
    the time of the totals, the uploads after it, totals too late to trust), not a copy of
    it. Empty if the rows hold no channel totals.
    """
    cols = ["channel_video_count", "channel_avg_views"]
    if rows.empty or not {"channel_views", "channel_video_count"} <= set(rows.columns):
        return pd.DataFrame(columns=cols)
    out = add_channel_history(rows)
    return out.sort_values("fetched_at").drop_duplicates("video_id", keep="last").set_index(
        "video_id")[cols]  # fmt: skip


def _video_from_row(
    row: pd.Series, earlier: pd.DataFrame, at_publish: pd.DataFrame | None = None
) -> VideoInput:
    """A ``VideoInput`` for a stored video, with the channel's *earlier* uploads as context.

    ``earlier`` may hold several snapshots per upload: each is counted as it was when this
    video went up (its last snapshot by then, else its first), as training does
    (``features._history_as_of_publish``), not with views gained since. ``at_publish``
    (:func:`channel_at_publish`) gives the channel's count and average views at publish, as
    in training; without it the row's own count is used and the average is unknown.
    """
    tags = row.get("tags")
    thumb = row.get("thumbnail_path")
    if row.get("channel_id") == "":
        # no channel (an old import): the other channel-less videos aren't its uploads, and
        # training gives such rows no history or gap
        earlier = earlier.iloc[:0]
    # an upload within SAME_UPLOAD_DAYS is this video's twin, neither history nor the last
    # upload, as in training (features._history_as_of_publish)
    earlier = earlier[
        earlier["published_at"] < row["published_at"] - pd.Timedelta(days=SAME_UPLOAD_DAYS)
    ]
    count, avg = row.get("channel_video_count"), np.nan
    if at_publish is not None and row.get("video_id") in at_publish.index:
        count, avg = at_publish.loc[row["video_id"], ["channel_video_count", "channel_avg_views"]]
    snaps = earlier.sort_values("fetched_at")
    by_then = snaps[snaps["fetched_at"] <= row["published_at"]]
    asof = pd.concat([by_then.drop_duplicates("video_id", keep="last"),
                      snaps.drop_duplicates("video_id", keep="first")])  # fmt: skip
    asof = asof.drop_duplicates("video_id", keep="first")  # the one by then, if any
    recent = asof.sort_values("published_at").tail(10)[::-1]
    ages = (recent["fetched_at"] - recent["published_at"]).dt.total_seconds() / 86400
    return VideoInput(
        title=str(row["title"]),
        description=str(row.get("description") or ""),
        tags=[t for t in str(tags).split("|") if t] if isinstance(tags, str) else [],
        category_id=str(row["category_id"]),
        duration_s=None if pd.isna(row.get("duration_s")) else float(row["duration_s"]),
        published_at=row["published_at"].to_pydatetime(),
        subscribers=None if pd.isna(row.get("subscribers")) else float(row["subscribers"]),
        channel_video_count=None if pd.isna(count) else float(count),
        # to_row divides this by the count (the video's own row): training's average back
        channel_total_views=None if pd.isna(avg) or pd.isna(count) else float(avg * count),
        recent_video_views=recent["views"].astype(float).tolist(),
        recent_video_age_days=ages.tolist(),
        history_as_of_publish=True,
        # by the snapshot's clock: a store dated ahead of this machine's (synth --now, a
        # clock running fast) is still a video already out
        as_of=None if pd.isna(row.get("fetched_at")) else row["fetched_at"].to_pydatetime(),
        thumbnail_path=thumb if isinstance(thumb, str) and thumb else None,
        # as training reads these columns: a missing caption flag is 0 (NaN would be truthy)
        caption=not pd.isna(row.get("caption")) and bool(row.get("caption")),
        hd=row.get("definition") != "sd",
        language=None if pd.isna(row.get("default_language")) else str(row["default_language"]),
        is_short=None if pd.isna(row.get("is_short")) else bool(row["is_short"]),
        days_since_last_upload=None if earlier.empty else
        (row["published_at"] - earlier["published_at"].max()).total_seconds() / 86400,
    )  # fmt: skip


def channel_name(rows: pd.DataFrame, channel_id: str) -> str:
    """The channel's stored title, or its id when there is none (a NaN title is truthy)."""
    title = rows["channel_title"].iloc[-1] if "channel_title" in rows else None
    return str(title) if isinstance(title, str) and title.strip() else channel_id


def current_subscribers(rows: pd.DataFrame) -> float:
    """The channel's subscriber count at its most recent fetch. ``subscribers`` holds each
    video's estimate at publish time, which for a channel that hasn't uploaded in months is
    out of date; ``subscribers_at_fetch`` (from ``load_dataset``) is the count when fetched."""
    return newest_channel_value(
        rows, "subscribers_at_fetch" if "subscribers_at_fetch" in rows else "subscribers"
    )


def newest_channel_value(rows: pd.DataFrame, col: str) -> float:
    """``col`` (a channel number) at the channel's most recent snapshot; NaN if never known."""
    if col not in rows:
        return np.nan
    known = rows.dropna(subset=[col])  # a snapshot with the count hidden says nothing
    if known.empty:
        return np.nan
    # the newest *channel* snapshot: each row carries the one nearest its own video fetch,
    # which for videos last refreshed long ago is an old one
    by = next((c for c in ("channel_fetched_at", "fetched_at") if c in known
               and known[c].notna().any()), None)  # fmt: skip
    if by == "channel_fetched_at":  # rows with no channel time say nothing about "newest"
        known = known.dropna(subset=[by])
    order = known.sort_values(by) if by else known
    return float(order[col].iloc[-1])


def next_video(latest: pd.DataFrame, now: datetime | None = None) -> VideoInput:
    """A typical next upload for a channel (``latest``: one row per video, oldest first): its
    usual category and length, its latest subscriber and video counts and its recent uploads
    as context.

    The uploads' views are from the newest snapshot, so their ages are measured to it too, as
    training pairs a snapshot's views with its age; ``as_of`` is that snapshot (no later than
    ``now``), so the wait to a publish slot, and with it the gap since the last upload, still
    counts from there: a channel refreshed a month ago doesn't look as if it had just uploaded.
    """
    subs = current_subscribers(latest)
    recent = latest.tail(10)
    at = pd.Timestamp(now or datetime.now(timezone.utc))
    at = at if at.tzinfo else at.tz_localize("UTC")
    if "fetched_at" in recent and pd.notna(recent["fetched_at"].iloc[-1]):
        # as of the newest upload's snapshot: the gap to a publish slot counts from it
        at = min(at, recent["fetched_at"].iloc[-1])
    ages = ((at - recent["published_at"]).dt.total_seconds() / 86400).clip(lower=0)
    if "fetched_at" in recent:
        # each upload's views are from its own last snapshot (a partial refresh leaves older
        # ones weeks behind): age them then, never below the newest upload's age, which sets
        # the gap since the last upload
        own = (recent["fetched_at"] - recent["published_at"]).dt.total_seconds() / 86400
        ages = own.where(own.notna(), ages).clip(lower=ages.iloc[-1])
    ages = ages.tolist()
    count = newest_channel_value(latest, "channel_video_count")
    total = newest_channel_value(latest, "channel_views")
    return VideoInput(
        title=str(recent["title"].iloc[-1]),
        subscribers=None if pd.isna(subs) else float(subs),
        channel_video_count=None if pd.isna(count) else float(count),
        channel_total_views=None if pd.isna(total) else float(total),
        as_of=at.to_pydatetime(),
        category_id=_mode(latest["category_id"], VideoInput.category_id),  # the default
        duration_s=float(latest["duration_s"].median()) if latest["duration_s"].notna().any()
        else None,
        recent_video_views=recent["views"].tolist()[::-1],
        recent_video_age_days=ages[::-1],
    )  # fmt: skip


def live_uploads(
    predictor: Predictor,
    df: pd.DataFrame,
    channel_id: str,
    *,
    max_age_days: float = 14,
    horizon_days: float = 30,
    now: datetime | None = None,
) -> pd.DataFrame:
    """Recent uploads still growing: their pace so far and where they are heading.

    Each video's latest snapshot goes through ``Predictor.track`` (the early-views nowcast),
    with the channel's uploads published *before* it as context. Empty if the model does not
    predict views or the channel has no uploads younger than ``max_age_days``. With ``now``,
    uploads that are no longer that young by then are left out too: a store not refreshed
    for months would otherwise list them as still growing.
    """
    cols = ["title", "age_days", "views", "expected_now", "pace", "low", "median", "high",
            "calibrated", "video_id"]  # fmt: skip
    if predictor.target != "views":
        return pd.DataFrame(columns=cols)
    videos = df[df["channel_id"] == channel_id]
    if videos.empty:  # e.g. a channel with no uploads: the frame may lack every other column
        return pd.DataFrame(columns=cols)
    videos = videos.sort_values("fetched_at")
    latest = videos.drop_duplicates("video_id", keep="last")
    if now is not None:
        cutoff = pd.Timestamp(now)
        cutoff = cutoff if cutoff.tzinfo else cutoff.tz_localize("UTC")  # naive is UTC
    age = (latest["fetched_at"] - latest["published_at"]).dt.total_seconds() / 86400
    at_publish = channel_at_publish(videos)  # the channel's figures as training has them
    rows = []
    for (_, row), a in zip(latest.iterrows(), age, strict=True):
        # under an hour: too early to compare with the model (its ages start there)
        if not MIN_AGE_DAYS <= a < min(max_age_days, horizon_days):
            continue
        since = None if now is None else (cutoff - row["published_at"]).total_seconds() / 86400
        if since is not None and not 0 <= since < min(max_age_days, horizon_days):
            continue  # too old by then, or not out yet
        earlier = videos[videos["published_at"] < row["published_at"]]  # every snapshot
        video = _video_from_row(row, earlier, at_publish)
        nc = predictor.track(video, float(row["views"]), float(a),
                             days=(horizon_days,))  # fmt: skip
        f = nc.forecast.iloc[-1]
        rows.append([row["title"], a, float(row["views"]), nc.expected_views, nc.vs_expected,
                     f["low"], f["median"], f["high"], nc.calibrated,
                     row.get("video_id")])  # fmt: skip
    out = pd.DataFrame(rows, columns=cols)
    return out.sort_values("age_days").reset_index(drop=True)


def pulse(
    predictor: Predictor,
    client: Any,
    channel_id: str,
    *,
    n: int = 5,
    history: int = 15,
    horizon_days: float = 30,
) -> pd.DataFrame:
    """Live version of :func:`live_uploads`: fetch a channel's latest uploads from the API now.

    Costs a few quota units (one channel call, one or two playlist pages, one videos call). The
    ``history`` older uploads are fetched too, as the channel context for each forecast.
    """
    from .collect import keep_video

    ch = client.channels([channel_id])
    if not ch or not ch[0].get("uploads_playlist"):
        raise ValueError(f"channel {channel_id} not found or has no uploads")
    ch = ch[0]
    ids = client.upload_ids(ch["uploads_playlist"], n + history)
    recs = [r for r in client.videos(ids) if keep_video(r, language=None)]
    if not recs:
        return live_uploads(predictor, pd.DataFrame(columns=["channel_id"]), channel_id)
    df = pd.DataFrame(recs).assign(
        channel_id=channel_id,
        subscribers=ch.get("subscribers"),
        channel_video_count=ch.get("channel_video_count"),
        # the totals too, and when they were fetched: training's count and average at
        # publish (channel_at_publish) need them, or the average is unknown
        channel_views=ch.get("channel_views"),
        channel_fetched_at=ch.get("fetched_at"),
    )
    for col in ("published_at", "fetched_at", "channel_fetched_at"):
        df[col] = pd.to_datetime(df[col], utc=True)
    live = live_uploads(predictor, df, channel_id, max_age_days=horizon_days,
                        horizon_days=horizon_days)  # fmt: skip
    return live.head(n)


def _live_section(live: pd.DataFrame, horizon_days: float) -> str:
    if live.empty:
        return ""
    body = "".join(
        f'<tr><td class="t">{_text(r.title)}</td><td>{r.age_days:.1f} d</td>'
        f"<td>{_fmt_views(r.views)}</td>{_ratio_cell(r.pace)}"
        f"<td>{_fmt_views(r.median)}</td><td>{_fmt_views(r.low)}–{_fmt_views(r.high)}</td></tr>"
        for r in live.itertuples()
    )
    note = (
        ""
        if live["calibrated"].all()
        else '<p class="note">No snapshot pairs to calibrate against yet, so these forecasts '
        "assume each video keeps its current pace. Run <code>ytviews refresh</code> regularly "
        "and retrain.</p>"
    )
    return f"""<section>
    <h2>Still growing</h2>
    <p>Uploads from the last few days: how far ahead of or behind the model's expectation each
    one is so far, and where that puts it at day {horizon_days:g}.</p>
    {note}
    <div class="scroll"><table><thead><tr><th>Video</th><th>Age</th><th>Views now</th>
    <th>Pace</th><th>Day {horizon_days:g}</th><th>Range</th></tr></thead>
    <tbody>{body}</tbody></table></div>
  </section>"""


def _terms_section(terms: pd.DataFrame) -> str:
    if terms.empty:
        return ""
    pills = "".join(
        f'<span class="pill {"up" if r.lift >= 1 else "down"}">{html.escape(r.term)} · '
        f"{r.lift:.2f}× · {r.n} videos</span>"
        for r in terms.itertuples()
    )
    return f"""<section>
    <h2>What's working</h2>
    <p>Title words whose videos did better (green) or worse (amber) than the model expected,
    compared with this channel's other uploads. The model already counts what it knows about
    words in general, so these point at what is specific to this audience. With a handful of
    videos each, treat them as ideas to test, not rules.</p>
    <div class="pills">{pills}</div>
  </section>"""


def _trained_on_channel(predictor: Predictor, latest: pd.DataFrame, videos: pd.DataFrame) -> bool:
    """Whether the model may have been trained on the channel's videos: any fetched before it
    was made (with or without a refit: the train split holds most of the videos)."""
    from .competitors import _seen_in_training

    # every upload: the report scores and plots them all, not only the newest
    return _seen_in_training(predictor, latest, videos, [latest["channel_id"].iloc[0]],
                             recent=None) if len(latest) else False  # fmt: skip


def channel_report_html(
    predictor: Predictor,
    df: pd.DataFrame,
    channel_id: str,
    *,
    timezone_name: str = "UTC",
    top: int = 5,
    live_horizon_days: float = 30,
    now: datetime | None = None,
) -> str:
    if now is not None and now.tzinfo is None:
        # one reading of a naive time for the whole report: UTC, as live_uploads and
        # next_video read it (publish_times would read it in timezone_name)
        now = now.replace(tzinfo=timezone.utc)
    # ``df``: every snapshot, so each video's history is as of its publish date (as training)
    table = outliers(predictor, df, channel_id, latest_only=True)
    # publish dates in the report's time zone, as its publish times are (outliers' are UTC)
    local = (df.drop_duplicates("video_id").set_index("video_id")["published_at"]
             .dt.tz_convert(timezone_name).dt.date)  # fmt: skip
    table["published_at"] = table["video_id"].map(local)
    live = live_uploads(predictor, df, channel_id, horizon_days=live_horizon_days,
                        now=now or datetime.now(timezone.utc))  # fmt: skip
    videos = df[df["channel_id"] == channel_id].sort_values("fetched_at")
    latest = videos.drop_duplicates("video_id", keep="last").sort_values("published_at")
    name = channel_name(latest, channel_id)
    subs = current_subscribers(latest)
    cat = _mode(latest["category_id"], "unknown")
    # slots from the report's "now", not the real date: the wait counts into the upload gap
    grid = predictor.publish_times(next_video(latest, now=now), timezone_name, start=now)
    best = grid.sort_values("median", ascending=False).head(3)
    beat = int((table["verdict"] == "beat expectations").sum())
    below = int((table["verdict"] == "below expectations").sum())
    in_sample = _trained_on_channel(predictor, latest, videos)
    # certain only after a refit on all data; a train-split model may have held these out
    surely = in_sample and predictor.meta.get("trained_on") == "all data"

    best_pills = "".join(
        f'<span class="pill">{r.weekday} {r.hour:02d}:00 · ~{_fmt_views(r.median)}</span>'
        for r in best.itertuples()
    )
    caveat = (
        '<p class="note">The model '
        + ("was" if surely else "may have been")
        + ' trained on these videos, so "expected" is in-sample and somewhat flattering. Treat '
        "small differences as noise.</p>"
        if in_sample
        else ""
    )
    created = (now or datetime.now(timezone.utc)).strftime("%d %B %Y")
    # each side only holds its own kind: a channel whose uploads all fell short has no wins
    # (table is sorted by factor, best first)
    wins = table[table["factor"] >= 1].head(top)
    misses = table[table["factor"] < 1].tail(top).iloc[::-1]
    subs_text = "hidden" if pd.isna(subs) else _fmt_views(subs)
    return f"""<meta charset="utf-8">
<title>{html.escape(name)} Channel Report</title>
<meta name="claude:viewport-fit-sides" content="cover">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
{FONTS}
<style>{CSS}{EXTRA_CSS}</style>
<main>
  <header>
    <span class="eyebrow">ytviews · channel report</span>
    <h1>{html.escape(name)}</h1>
    <ul class="facts">
      <li><b>{subs_text}</b> subscribers</li>
      <li><b>{len(table)}</b> uploads analysed</li>
      <li>median <b>{_fmt_views(table["views"].median())}</b> views</li>
      <li>category <b>{html.escape(CATEGORY_NAMES.get(str(cat), str(cat)))}</b></li>
    </ul>
    <p class="lead">{beat} uploads beat the model's expectation by more than its usual range;
    {below} fell short of it.</p>
    {caveat}
  </header>
  <section>
    <h2>Every upload against expectations</h2>
    <figure>{_timeline_svg(table)}
      <figcaption>Dots are actual views (green above expectation, amber below); the line is
      what the model expected for each video at the age it was measured.</figcaption>
    </figure>
  </section>
  {_live_section(live, live_horizon_days)}
  {_terms_section(title_terms(table))}
  <section>
    <h2>Biggest wins</h2>
    {_side_table(wins, "No upload beat the model's expectation.")}
  </section>
  <section>
    <h2>Biggest misses</h2>
    {_side_table(misses, "No upload fell short of the model's expectation.")}
  </section>
  <section>
    <h2>When to publish next</h2>
    <p>Predicted views after 7 days for the next upload, by weekday and hour
    ({html.escape(timezone_name)}). Darker is better.</p>
    <div class="pills">{best_pills}</div>
    {_heatmap(grid)}
  </section>
  <footer>Generated {created} by <code>ytviews channel-report</code></footer>
</main>
"""


def write_channel_report(
    predictor: Predictor, df: pd.DataFrame, channel_id: str, out: str | Path, **kwargs
) -> Path:
    out = Path(out)
    out.write_text(
        '<!doctype html>\n<html lang="en">\n'
        + channel_report_html(predictor, df, channel_id, **kwargs),
        encoding="utf-8",
    )
    return out
