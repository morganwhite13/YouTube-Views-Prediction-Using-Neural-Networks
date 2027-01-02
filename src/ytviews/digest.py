"""A short weekly summary of a channel, in Markdown (easy to email, paste or commit).

``ytviews digest`` answers "what happened this week and what should I try next": subscriber and
view growth from the stored snapshots, how each new upload is pacing against the model, the
biggest surprises among recent uploads, and a few concrete things to try. The full picture is in
``ytviews channel-report``; this is the version you read in a minute.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from .analysis import outliers, title_terms
from .channel_report import channel_name, live_uploads, next_video
from .predictor import Predictor

RECENT_DAYS = 90  # surprises are picked from uploads published this recently


def _fmt(n: float) -> str:
    if n is None or pd.isna(n):
        return "n/a"
    sign = "-" if n < 0 else ""
    n = abs(n)
    for unit, div in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if n >= div:
            return f"{sign}{n / div:.1f}{unit}"
    return f"{sign}{n:.0f}"


def _cell(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def subscriber_change(
    df: pd.DataFrame, channel_id: str, start: pd.Timestamp, end: pd.Timestamp | None = None
) -> tuple:
    """(subscribers at ``end``, change since ``start``) from the channel snapshots in ``df``.

    Video snapshots carry the *nearest* channel snapshot, which can be later than ``end``;
    those are left out so the period's numbers don't include growth after it.
    """
    if "channel_fetched_at" not in df or "subscribers_at_fetch" not in df:
        return np.nan, np.nan
    snaps = (
        df.loc[df["channel_id"] == channel_id, ["channel_fetched_at", "subscribers_at_fetch"]]
        .dropna()
        .drop_duplicates("channel_fetched_at")
        .sort_values("channel_fetched_at")
    )
    if end is not None:
        snaps = snaps[snaps["channel_fetched_at"] <= end]
    if snaps.empty:
        return np.nan, np.nan
    now = float(snaps["subscribers_at_fetch"].iloc[-1])
    before = snaps[snaps["channel_fetched_at"] <= start]
    after = snaps[snaps["channel_fetched_at"] > start]
    # a change needs a snapshot inside the period and one from about its start: an older
    # baseline would count months of growth as this period's
    period = (end - start) if end is not None else None
    if (
        before.empty
        or snaps["channel_fetched_at"].iloc[-1] <= start
        or (period is not None and before["channel_fetched_at"].iloc[-1] < start - period)
    ):
        return now, np.nan
    # the count at the period's start, between the snapshots either side of it: the one before
    # alone can be most of a period older, and that period's growth would count again here
    at_start = _at(
        start,
        before["channel_fetched_at"].iloc[-1],
        float(before["subscribers_at_fetch"].iloc[-1]),
        after["channel_fetched_at"].iloc[0],
        float(after["subscribers_at_fetch"].iloc[0]),
    )
    return now, now - at_start


def _at(t, t0, v0: float, t1, v1: float) -> float:
    """The value at ``t`` on the line from (t0, v0) to (t1, v1)."""
    span = (t1 - t0).total_seconds()
    return v0 if span <= 0 else v0 + (v1 - v0) * (t - t0).total_seconds() / span


SAME_RUN = timedelta(hours=1)  # a channel's stats are fetched soon after its videos
CHANNEL_STAT_COLUMNS = ("subscribers_at_fetch", "channel_views", "channel_video_count")


def _channel_stats_as_of(rows: pd.DataFrame, end: pd.Timestamp) -> pd.DataFrame:
    """``rows`` with each row's channel snapshot replaced by the newest one on or before
    ``end`` when it was later: a video snapshot carries the *nearest* channel snapshot, and one
    from after the period would bring later subscribers and totals into it. With no such
    snapshot the values are blank."""
    if "channel_fetched_at" not in rows:
        return rows
    cols = [c for c in CHANNEL_STAT_COLUMNS if c in rows]
    late = rows["channel_fetched_at"] > end
    if not late.any():
        return rows
    rows = rows.copy()
    keep = ~late & rows["channel_fetched_at"].notna()
    snaps = rows.loc[keep, ["channel_id", "channel_fetched_at", *cols]]
    snaps = snaps.drop_duplicates(["channel_id", "channel_fetched_at"])
    snaps = snaps.sort_values("channel_fetched_at")
    rows.loc[late, ["channel_fetched_at", *cols]] = np.nan
    if not snaps.empty:
        idx = rows.index[late]
        query = rows.loc[idx, ["channel_id", "fetched_at"]].assign(_i=idx).sort_values("fetched_at")
        query["fetched_at"] = query["fetched_at"].astype(snaps["channel_fetched_at"].dtype)
        got = pd.merge_asof(query, snaps, left_on="fetched_at", right_on="channel_fetched_at",
                            by="channel_id", direction="backward")  # fmt: skip
        got = got.set_index("_i")
        for c in ["channel_fetched_at", *cols]:
            rows.loc[got.index, c] = got[c]
    return rows


def _subscribers_as_of(rows: pd.DataFrame) -> pd.DataFrame:
    """``rows`` with subscribers at publish estimated again from the channel snapshots they
    carry (after :func:`_channel_stats_as_of`, none later than the period)."""
    from .store import subscribers_at_publish

    rows = rows.copy()
    snaps = rows.loc[rows["channel_fetched_at"].notna(),
                     ["channel_id", "channel_fetched_at", "subscribers_at_fetch"]]  # fmt: skip
    snaps = snaps.rename(columns={"subscribers_at_fetch": "subscribers"})
    snaps = snaps.drop_duplicates(["channel_id", "channel_fetched_at"])
    rows["subscribers"] = rows["subscribers_at_fetch"]  # a single snapshot: its count
    rows["subscribers"] = subscribers_at_publish(rows, snaps.sort_values("channel_fetched_at"))
    return rows


def views_gained(
    df: pd.DataFrame, channel_id: str, start: pd.Timestamp, max_baseline_age=None
) -> tuple[float, int]:
    """Views the channel's tracked videos gained since ``start``, and how many videos that
    covers. A video counts if it has a snapshot from before ``start`` (no older than
    ``max_baseline_age`` before it, when given: an older one would count months of views as
    the period's) or was published after it (then all its views are new)."""
    rows = df[df["channel_id"] == channel_id].sort_values("fetched_at")
    gained, n = 0.0, 0
    for _, video in rows.groupby("video_id"):
        last = float(video["views"].iloc[-1])
        if video["published_at"].iloc[-1] >= start:
            gained, n = gained + last, n + 1
            continue
        before = video[video["fetched_at"] <= start]
        after = video[video["fetched_at"] > start]
        if after.empty:
            continue
        published = video["published_at"].iloc[-1]
        if max_baseline_age is not None:
            before = before[before["fetched_at"] >= start - max_baseline_age]
        if (
            before.empty
            and pd.notna(published)
            and (max_baseline_age is None or published >= start - max_baseline_age)
        ):
            # published shortly before the period, first measured in it: 0 views at publish
            # is its baseline (else it counts in no period's views at all)
            t0, v0 = published, 0.0
        elif before.empty:
            continue
        else:
            t0, v0 = before["fetched_at"].iloc[-1], float(before["views"].iloc[-1])
        # its views at the start, between the snapshots either side: the one before alone
        # can be most of a period older, and that period's views would count again here
        base = _at(start, t0, v0, after["fetched_at"].iloc[0], float(after["views"].iloc[0]))
        gained, n = gained + last - base, n + 1
    return gained, n


def weekly_digest(
    predictor: Predictor,
    df: pd.DataFrame,
    channel_id: str,
    *,
    days: float = 7,
    end: pd.Timestamp | None = None,
    timezone_name: str = "UTC",
    top: int = 3,
) -> str:
    """The digest for ``channel_id`` over the ``days`` before ``end`` (default: the newest
    snapshot in ``df``, so an old database gives a digest of its last week, not an empty one).

    ``df`` is the full dataset with every snapshot (``load_dataset(all_snapshots=True)``).
    """
    if predictor.target != "views":
        raise ValueError(f"this needs a views model; this model predicts {predictor.target}")
    rows = df[df["channel_id"] == channel_id]
    if rows.empty:
        raise ValueError(f"no stored videos for channel {channel_id}")
    if end is None:
        # the newest snapshot; a channel snapshot from the same collection run (seconds or
        # minutes after its videos) belongs to it, not to after the period
        end = rows["fetched_at"].max()
        if "channel_fetched_at" in rows:
            same_run = rows["channel_fetched_at"][
                rows["channel_fetched_at"].between(end, end + SAME_RUN)
            ]
            end = same_run.max() if not same_run.empty else end
    end = pd.Timestamp(end)
    end = end if end.tzinfo else end.tz_localize("UTC")
    start = end - timedelta(days=days)
    # subscribers at publish came from every stored channel snapshot, including ones after
    # the period that no video row carries (a stats-only refresh): always re-estimated from
    # the snapshots up to its end
    later_sizes = "channel_fetched_at" in rows
    rows = rows[rows["fetched_at"] <= end]  # nothing measured after the period counts
    if rows.empty:
        raise ValueError(f"no snapshots of channel {channel_id} on or before {end:%Y-%m-%d}")
    rows = _channel_stats_as_of(rows, end)
    if later_sizes:  # subscribers at publish were interpolated towards sizes after the period
        rows = _subscribers_as_of(rows)
    latest = rows.sort_values("fetched_at").drop_duplicates("video_id", keep="last")
    latest = latest.sort_values("published_at")
    name = channel_name(latest, channel_id)
    # Scored with history as of each publish date (all snapshots), as in training; each video
    # once, at its newest snapshot; then narrowed below.
    scored = outliers(predictor, rows, channel_id, latest_only=True)

    from zoneinfo import ZoneInfo

    tz = ZoneInfo(timezone_name)  # the dates as the reader's calendar has them, as the slots
    s_local, e_local = start.tz_convert(tz), end.tz_convert(tz)
    s_fmt = "%d %b %Y" if s_local.year != e_local.year else "%d %b"
    out = [f"# {name}: {s_local:{s_fmt}} - {e_local:%d %b %Y}", ""]
    if rows["fetched_at"].max() <= start:  # nothing measured in the period: not "no uploads"
        out += [f"No snapshots of this channel between {s_local:%d %b} and {e_local:%d %b %Y}: "
                f"it was last collected {rows['fetched_at'].max().tz_convert(tz):%d %b %Y}. "
                "Collect it to see this period.", ""]  # fmt: skip
        return "\n".join(out)
    subs, subs_delta = subscriber_change(rows, channel_id, start, end)
    gained, n_gained = views_gained(rows, channel_id, start, max_baseline_age=end - start)
    facts = []
    if not pd.isna(subs):
        delta = "" if pd.isna(subs_delta) else f" ({'+' if subs_delta >= 0 else ''}"
        delta += "" if pd.isna(subs_delta) else f"{_fmt(subs_delta)} this period)"
        facts.append(f"**{_fmt(subs)}** subscribers{delta}")
    if n_gained:
        facts.append(f"**{_fmt(gained)}** views gained across {n_gained} tracked videos")
    new = latest[latest["published_at"] >= start]
    facts.append(f"**{len(new)}** new upload{'s' if len(new) != 1 else ''}")
    out += [f"- {f}" for f in facts] + [""]

    out += ["## New uploads", ""]
    if new.empty:
        gaps = latest["published_at"].diff().dt.total_seconds().dropna() / 86400
        typical = (
            f" The channel usually uploads every {gaps.median():.0f} days." if len(gaps) else ""
        )
        out += [f"Nothing published this period.{typical}", ""]
    else:
        horizon = max(30, days + 1)  # older uploads in a long period still get a row
        live = live_uploads(predictor, rows, channel_id,
                            max_age_days=days + 1, horizon_days=horizon)  # fmt: skip
        live = live[live["video_id"].isin(set(new["video_id"]))]  # titles can repeat
        if live.empty:
            out += ["New uploads were published, but none has a snapshot yet to judge pace.", ""]
        else:
            out += [f"| upload | age | views | vs expected | {horizon:g}-day forecast |",
                    "|---|---|---|---|---|"]  # fmt: skip
            for r in live.itertuples():
                out.append(
                    f"| {_cell(r.title)} | {r.age_days:.1f} d | {_fmt(r.views)} | "
                    f"{r.pace:.2f}x | {_fmt(r.median)} ({_fmt(r.low)}-{_fmt(r.high)}) |"
                )
            if not live["calibrated"].all():
                out.append("_No snapshot pairs to calibrate against yet: these forecasts "
                           "assume each upload keeps its current pace._")  # fmt: skip
            out.append("")

    recent_ids = set(latest.loc[latest["published_at"] >= end - timedelta(days=RECENT_DAYS),
                                "video_id"])  # fmt: skip
    table = scored[scored["video_id"].isin(recent_ids)].reset_index(drop=True)
    if len(table) >= 2:
        out += [f"## Surprises (uploads from the last {RECENT_DAYS} days)", ""]
        # only uploads outside the model's range: within it, a miss is just noise
        beat = table[table["verdict"] == "beat expectations"].head(top)
        short = table[table["verdict"] == "below expectations"].iloc[::-1].head(top)
        for label, part in (("Beat expectations", beat), ("Fell short", short)):
            for r in part.itertuples():
                out.append(f"- {label}: **{_cell(r.title)}**, {_fmt(r.views)} views vs "
                           f"~{_fmt(r.expected)} expected ({r.factor:.2f}x)")  # fmt: skip
        if beat.empty and short.empty:
            out.append(f"Every one of the {len(table)} recent uploads landed within the model's "
                       "expected range.")  # fmt: skip
        out.append("")

    out += ["## Try next", ""]
    grid = predictor.publish_times(
        next_video(latest, now=end.to_pydatetime()), timezone_name, start=end.to_pydatetime()
    )
    slots = grid.sort_values("median", ascending=False).head(3)
    when = ", ".join(f"{r.weekday} {r.hour:02d}:00" for r in slots.itertuples())
    best = _fmt(slots["median"].iloc[0])
    out.append(f"- Publish around **{when}** ({timezone_name}): the model's best slots for a "
               f"typical upload, about {best} views in 7 days.")  # fmt: skip
    terms = title_terms(scored)
    good = terms[terms["lift"] > 1].head(top)
    if not good.empty:
        words = ", ".join(f'"{r.term}" ({r.lift:.1f}x, {r.n} videos)' for r in good.itertuples())
        out.append(f"- Title words that have beaten expectations on this channel: {words}.")
    out += ["", "_Expectations come from the model; with few videos, treat these as hints._", ""]
    return "\n".join(out)
