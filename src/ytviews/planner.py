"""Plan a video: every tool in one pass.

Starting from a draft (title, description, optional thumbnails, channel context) the planner

1. predicts the draft and explains the number,
2. generates and ranks title ideas (rules, optionally Claude, plus any you supply),
3. ranks the thumbnails you supply (if the model uses thumbnails),
4. finds the best publish slot in the coming week for the improved video,
5. predicts the *combined* result - the real joint effect, not a product of separate gains -
   and keeps the draft if the combination doesn't beat it.
"""

from __future__ import annotations

import base64
import html
import json
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .predictor import Prediction, Predictor, VideoInput, _pinned
from .report_html import CSS, FONTS, _fmt_views
from .suggest import suggest_titles

PAIR_TITLES = 5  # titles tried with every thumbnail
OPTION_LEVER = {"title": "title", "thumbnail_path": "thumbnail", "published_at": "publish time"}
LEVERS = {"title text": "title", "title style": "title", "thumbnail": "thumbnail",
          "thumbnail text vs title": "title", "publish time": "publish time"}  # fmt: skip


@dataclass
class Plan:
    draft: VideoInput
    draft_prediction: Prediction
    explanation: Any  # explain.Explanation
    titles: pd.DataFrame
    thumbnails: pd.DataFrame | None
    slots: pd.DataFrame  # the whole weekday x hour grid
    best: VideoInput
    best_prediction: Prediction
    timezone: str
    target: str = "views"
    uplift_explanation: Any = None  # explain.Explanation of best relative to the draft
    skip_cost: dict[str, float] | None = None  # lever -> best / (best without that change)
    # ``best`` with the gap since the last upload as it will be at its publish time (``best``
    # keeps the draft's, so slots compare as slots): what a recorded plan is reviewed against
    best_as_published: VideoInput | None = None

    def uplift_by_lever(self) -> pd.DataFrame:
        """How much of the uplift each change accounts for (exact Shapley, multiplicative)."""
        if self.uplift_explanation is None:
            return pd.DataFrame(columns=["lever", "factor"])
        eff = self.uplift_explanation.effects
        levers = dict(LEVERS)
        # the thumbnail's text against the title moves with either: credited to the one that
        # changed (the title when both did), not to a title left as it was
        if self.best.title == self.draft.title and self.best.thumbnail_path != (
            self.draft.thumbnail_path
        ):
            levers["thumbnail text vs title"] = "thumbnail"
        lever = eff["group"].map(levers).fillna("other")
        out = eff.groupby(lever)["log_effect"].sum()
        out = out[out.abs() > 1e-6].sort_values(ascending=False)
        skip = self.skip_cost or {}
        return pd.DataFrame(
            {
                "lever": out.index,
                "factor": np.exp(out.to_numpy()),
                "skip_cost": [skip.get(k, np.nan) for k in out.index],
            }
        )

    @property
    def uplift(self) -> float:
        return (self.best_prediction.median + 1) / (self.draft_prediction.median + 1)

    @property
    def top_slots(self) -> pd.DataFrame:
        return self.slots.sort_values("median", ascending=False).head(5)

    def changes(self, names: dict[str, str] | None = None) -> list[str]:
        """What to change, in words; ``names`` maps thumbnail paths to the names the user
        knows them by (uploads are saved under temporary names)."""
        out = []
        if self.best.title != self.draft.title:
            out.append(f'Use the title "{self.best.title}"')
        if self.best.thumbnail_path and self.best.thumbnail_path != self.draft.thumbnail_path:
            out.append(f"Use the thumbnail {_display(self.best.thumbnail_path, names)}")
        if self.best.published_at is not None and self.best.published_at != self.draft.published_at:
            local = self.best.published_at
            out.append(f"Publish on {local:%A %d %b} at {local:%H:%M} ({self.timezone})")
        return out or ["Keep the draft as it is: none of the alternatives beat it"]

    def to_dict(self) -> dict[str, Any]:
        def video(v: VideoInput) -> dict[str, Any]:
            d = asdict(v)
            d["published_at"] = v.published_at.isoformat() if v.published_at else None
            return d

        records = self.slots.assign(published_at=self.slots["published_at"].astype(str))
        return _finite(
            {
                "target": self.target,
                "draft": video(self.draft),
                "draft_prediction": self.draft_prediction.as_dict(),
                "best": video(self.best),
                "best_prediction": self.best_prediction.as_dict(),
                "uplift": self.uplift,
                "changes": self.changes(),
                "uplift_by_lever": self.uplift_by_lever().to_dict(orient="records"),
                "explanation": self.explanation.effects.to_dict(orient="records"),
                "titles": self.titles.to_dict(orient="records"),
                "thumbnails": None
                if self.thumbnails is None
                else self.thumbnails.to_dict(orient="records"),
                "top_slots": records.sort_values("median", ascending=False)
                .head(5)
                .to_dict(orient="records"),
            }
        )


def _finite(x: Any) -> Any:
    """NaN and infinities as None: strict JSON (the API, ``--json``) has no NaN."""
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_finite(v) for v in x]
    if isinstance(x, float | np.floating) and not np.isfinite(x):
        return None
    return x


def make_plan(
    predictor: Predictor,
    video: VideoInput,
    *,
    extra_titles: list[str] | None = None,
    thumbnails: list[str] | None = None,
    timezone_name: str = "UTC",
    use_llm: bool = False,
    client: Any = None,
) -> Plan:
    # the draft's gap since the last upload, kept for every version: a different publish time
    # then changes only the hour and day, and the uplift credits it to "publish time"
    # one "now" for every prediction below: an undated draft's versions would otherwise each
    # be scored at their own moment, and a minute or hour boundary would rank them by timing
    from zoneinfo import ZoneInfo

    if video.published_at is not None and video.published_at.tzinfo is None:
        # a naive time is local, as publish_times reads it
        video = replace(video, published_at=video.published_at.replace(
            tzinfo=ZoneInfo(timezone_name)))  # fmt: skip
    given_as_of = video.as_of
    raw = _pinned(video)
    video = raw.with_fixed_gap()
    draft_pred = predictor.predict(video)[0]
    explanation = predictor.explain(video)

    titles = suggest_titles(predictor, video, use_llm=use_llm, extra=extra_titles, client=client)
    options: dict[str, Any] = {"title": str(titles.iloc[0]["title"])}
    improved = replace(video, **options)

    ranked_thumbs = None
    candidates = list(dict.fromkeys([t for t in [video.thumbnail_path, *(thumbnails or [])] if t]))
    if candidates and predictor.features.uses_thumbnails:
        # titles and thumbnails interact in the network: pick the best pair among the top
        # titles, not the best thumbnail for the title that was best with the draft's one
        top = list(titles["title"].head(PAIR_TITLES))
        pair = predictor.compare_grid(video, top, candidates).iloc[0]
        options = {"title": str(pair["title"]), "thumbnail_path": str(pair["thumbnail"])}
        improved = replace(video, **options)
        ranked_thumbs = predictor.compare_thumbnails(improved, candidates)

    # the slots start from the pinned now (a given as_of may be an old snapshot's: then from
    # the real clock, as before), so the grid's first day and the predictions agree
    start = raw.as_of if given_as_of is None else None
    if video.published_at is not None and video.published_at > raw._now():
        # a draft dated ahead: its week, not the coming one (scored with that date's gap)
        day = video.published_at.astimezone(ZoneInfo(timezone_name)).replace(
            hour=0, minute=0, second=0, microsecond=0)  # fmt: skip
        start = day - timedelta(hours=1)  # the grid starts after start's hour: at midnight

    def slot_grid(version: VideoInput) -> pd.DataFrame:
        grid = predictor.publish_times(version, timezone_name, start=start)
        # a draft dated later today: its day's hours already gone are no slot to recommend
        ahead = grid[grid["published_at"] > pd.Timestamp(raw._now())]
        return (ahead if len(ahead) else grid).reset_index(drop=True)

    slots = slot_grid(improved)
    best_slot = slots.loc[slots["median"].idxmax()]
    options["published_at"] = best_slot["published_at"].to_pydatetime()

    # Each pick was made with the others partly fixed, and changes interact, so adopt the
    # subset of changes that predicts best. The empty subset is the draft: never worse.
    options = {k: v for k, v in options.items() if v != getattr(video, k)}
    subsets = [dict(c) for r in range(len(options) + 1) for c in combinations(options.items(), r)]
    versions = [replace(video, **sub) for sub in subsets]
    preds = predictor.predict(versions)
    i = max(range(len(preds)), key=lambda j: (preds[j].median, -len(subsets[j])))
    best, best_pred = (video, draft_pred) if not subsets[i] else (versions[i], preds[i])
    # the tables describe the version recommended: the search may have kept the draft's
    # title or thumbnail, and then the pair they were ranked with isn't the plan
    kept = replace(video, title=best.title, thumbnail_path=best.thumbnail_path)
    if (kept.title, kept.thumbnail_path) != (improved.title, improved.thumbnail_path):
        if ranked_thumbs is not None:
            ranked_thumbs = predictor.compare_thumbnails(replace(video, title=best.title),
                                                         candidates)  # fmt: skip
        slots = slot_grid(kept)
    skip_cost = {}
    for key in subsets[i]:
        without = {k: v for k, v in subsets[i].items() if k != key}
        j = subsets.index(without)
        skip_cost[OPTION_LEVER[key]] = (best_pred.median + 1) / (preds[j].median + 1)
    uplift = predictor.explain(best, reference=video) if best is not video else None
    # the gap fixed for its own publish time; the "now" left as given, so a review dates an
    # undated plan by when it was made, as before
    as_published = replace(best, days_since_last_upload=raw.days_since_last_upload)
    as_published = replace(as_published.with_fixed_gap(), as_of=given_as_of)
    return Plan(
        video, draft_pred, explanation, titles, ranked_thumbs, slots, best, best_pred,
        timezone_name, predictor.target, uplift, skip_cost, as_published,
    )  # fmt: skip


# --------------------------------------------------------------------------- HTML


def _thumb_tag(path: str | None, names: dict[str, str] | None = None) -> str:
    if not path:
        return ""
    p = Path(path)
    try:
        data = p.read_bytes()
    except OSError:
        return ""
    if len(data) > 1_500_000:
        return ""
    mime = "image/png" if data[:4] == b"\x89PNG" else "image/jpeg"
    return (
        f'<img alt="{html.escape(_display(path, names))}" src="data:{mime};base64,'
        f'{base64.b64encode(data).decode()}" style="width:100%;max-width:320px;'
        'border-radius:6px;display:block">'
    )


PLAN_CSS = """
.compare { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
  gap: 16px; }
.card { background: var(--surface); border: 1px solid var(--rule); border-radius: 8px;
  padding: 16px; display: grid; gap: 8px; align-content: start; min-width: 0; }
.card.best { border-color: var(--accent); }
.big { font: 600 34px/1.1 var(--display); font-variant-numeric: tabular-nums; }
.sub { color: var(--muted); font-size: 13px; }
ol.changes { margin: 0; padding-left: 22px; display: grid; gap: 6px; }
td.t { white-space: normal; text-align: left; min-width: 200px; }
"""


def _display(path: str, names: dict[str, str] | None) -> str:
    return (names or {}).get(str(path)) or Path(path).name


def plan_html(plan: Plan, names: dict[str, str] | None = None) -> str:
    unit = plan.target
    d, b = plan.draft_prediction, plan.best_prediction

    def card(label: str, video: VideoInput, pred: Prediction, cls: str = "") -> str:
        return (
            f'<div class="card {cls}"><span class="eyebrow">{label}</span>'
            f"{_thumb_tag(video.thumbnail_path, names)}"
            f"<strong>{html.escape(video.title)}</strong>"
            f'<span class="big">~{_fmt_views(pred.median)}</span>'
            f'<span class="sub">{unit} after {video.age_days:g} days · range '
            f"{_fmt_views(pred.low)}–{_fmt_views(pred.high)}</span></div>"
        )

    effects = "".join(
        f"<tr><td>{html.escape(r.group)}</td><td>×{r.factor:.2f}</td></tr>"
        for r in plan.explanation.effects.itertuples()
    )
    titles = "".join(
        f'<tr><td class="t">{html.escape(r.title)}</td><td>{html.escape(r.source)}</td>'
        f"<td>{_fmt_views(r.median)}</td><td>{r.vs_best:.0%}</td></tr>"
        for r in plan.titles.head(8).itertuples()
    )
    thumbs = ""
    if plan.thumbnails is not None:
        rows = "".join(
            f'<tr><td class="t">{html.escape(_display(r.thumbnail, names))}</td>'
            f"<td>{_fmt_views(r.median)}</td><td>{r.vs_best:.0%}</td></tr>"
            for r in plan.thumbnails.itertuples()
        )
        thumbs = (
            '<section><h2>Thumbnails</h2><div class="scroll"><table><thead><tr><th>File</th>'
            f"<th>Expected</th><th>vs best</th></tr></thead><tbody>{rows}</tbody></table></div>"
            "</section>"
        )
    slots = "".join(
        f"<tr><td>{r.weekday}</td><td>{r.hour:02d}:00</td><td>{_fmt_views(r.median)}</td></tr>"
        for r in plan.top_slots.itertuples()
    )
    changes = "".join(f"<li>{html.escape(c)}</li>" for c in plan.changes(names))
    levers = plan.uplift_by_lever()
    lever_rows = "".join(
        f"<tr><td>{html.escape(r.lever)}</td><td>×{r.factor:.2f}</td><td>"
        f"{'–' if np.isnan(r.skip_cost) else f'−{1 - 1 / r.skip_cost:.0%}'}</td></tr>"
        for r in levers.itertuples()
    )
    uplift_section = (
        "<section><h2>Where the uplift comes from</h2><p>Each change's share of the gain, "
        "with interactions between changes split fairly (Shapley values). The factors "
        f"multiply to the {plan.uplift:.2f}× total. The last column is what skipping only that "
        'change would cost, with the others kept.</p><div class="scroll"><table><thead><tr>'
        "<th>Change</th><th>Share of uplift</th><th>If you skip it</th></tr></thead>"
        f"<tbody>{lever_rows}</tbody></table></div>"
        "</section>"
        if len(levers)
        else ""
    )
    n = len(plan.changes()) if plan.best is not plan.draft else 0
    headline = (
        f"{plan.uplift:.2f}× the {unit} with {n} change{'s' if n != 1 else ''}"
        if n
        else "Your draft is already the best version found"
    )
    created = datetime.now(timezone.utc).strftime("%d %B %Y")
    return f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<title>Video Plan</title>
<meta name="claude:viewport-fit-sides" content="cover">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
{FONTS}
<style>{CSS}{PLAN_CSS}</style>
<main>
  <header>
    <span class="eyebrow">ytviews · video plan</span>
    <h1>{headline}</h1>
    <p class="lead">The draft is expected to reach about {_fmt_views(d.median)} {unit}. The best
    combination of title, thumbnail and publish time found below reaches about
    {_fmt_views(b.median)}. Both are model estimates with wide ranges.</p>
  </header>
  <div class="compare">{card("Your draft", plan.draft, d)}{
        card("Best found", plan.best, b, "best")
    }</div>
  <section><h2>What to change</h2><ol class="changes">{changes}</ol></section>
  {uplift_section}
  <section>
    <h2>Why the draft scores what it does</h2>
    <p>Each factor multiplies what an average video of the same age gets.</p>
    <div class="scroll"><table><thead><tr><th>Feature group</th><th>Effect</th></tr></thead>
    <tbody>{effects}</tbody></table></div>
  </section>
  <section>
    <h2>Title ideas</h2>
    <p>Check that the winner is still an honest description of the video.</p>
    <div class="scroll"><table><thead><tr><th>Title</th><th>Source</th><th>Expected</th>
    <th>vs best</th></tr></thead><tbody>{titles}</tbody></table></div>
  </section>
  {thumbs}
  <section>
    <h2>Best publish slots ({html.escape(plan.timezone)})</h2>
    <div class="scroll"><table><thead><tr><th>Day</th><th>Time</th><th>Expected</th></tr>
    </thead><tbody>{slots}</tbody></table></div>
  </section>
  <footer>Generated {created} by <code>ytviews plan</code></footer>
</main>
"""


# --------------------------------------------------------------------------- schedule


def schedule(
    predictor: Predictor,
    videos: list[VideoInput],
    *,
    timezone_name: str = "UTC",
    days: int = 7,
    start: datetime | None = None,
) -> pd.DataFrame:
    """Spread several planned videos over the coming days, at most one upload per day.

    Each video gets its best hour on each candidate day, scored with the gap since the
    channel's last upload as it will be then, and the days are assigned to maximise the total
    predicted views (an exact assignment, not first come first served). The horizon grows to
    one day per video if there are more videos than ``days``. The other planned videos don't
    count as uploads here, neither for the gap nor for stealing views ("one per day" is the
    guard); :func:`calendar` plans with the gaps between them.
    """
    from scipy.optimize import linear_sum_assignment

    if not videos:
        raise ValueError("no videos to schedule")
    n_days = max(days, len(videos))
    weeks = -(-n_days // 7)
    # read the clock once: if midnight passed between videos, their day indexes would name
    # different dates and two videos could land on one day
    start = start or datetime.now(timezone.utc)
    if start.tzinfo is None:  # a naive start is local time, as publish_times (and calendar)
        from zoneinfo import ZoneInfo  # read it; the gaps and "now" would read it as UTC

        start = start.replace(tzinfo=ZoneInfo(timezone_name))
    grids = []
    for video in videos:
        # one call over local calendar days: stepping weeks in absolute time could land a
        # week on the wrong local date across a daylight-saving change
        grid = predictor.publish_times(video, timezone_name, start=start, days=7 * weeks)
        grid = grid.sort_values("published_at").reset_index(drop=True)
        dates = grid["published_at"].map(lambda t: t.date())  # local calendar day of each slot
        grid["day"] = [(d - dates.iloc[0]).days for d in dates]
        grids.append(grid[grid["day"] < n_days])
    best = [g.loc[g.groupby("day")["median"].idxmax()].set_index("day") for g in grids]
    # the grids hold the gap at their first slot; a video put on day 6 waits 6 more days
    # (a gap given outright is the gap as of start: it grows the same way)
    for i, b in enumerate(best):
        v = videos[i] if videos[i].as_of is not None else replace(videos[i], as_of=start)
        versions = [replace(_gap_at(v, t, start), published_at=t) for t in b["published_at"]]
        b["median"] = [p.median for p in predictor.predict(versions)]
    # most total views (as calendar): a sum of log-views would trade a big video's views
    # for a small one's
    value = np.array([b["median"].reindex(range(n_days)).fillna(-np.inf).to_numpy()
                      for b in best])  # fmt: skip
    value[~np.isfinite(value)] = -1e18
    rows, cols = linear_sum_assignment(-value)
    out = []
    for i, d in zip(rows, cols, strict=True):
        slot = best[i].loc[d]
        own_best = best[i]["median"].max()
        out.append({
            "title": videos[i].title,
            "published_at": slot["published_at"],
            "weekday": slot["weekday"],
            "hour": int(slot["hour"]),
            "median": float(slot["median"]),
            "vs_own_best": float(slot["median"] / own_best),
        })  # fmt: skip
    return pd.DataFrame(out).sort_values("published_at").reset_index(drop=True)


def _gap_at(video: VideoInput, t: datetime, start: datetime) -> VideoInput:
    """``video`` with its gap since the last upload as it will be when published at ``t``."""
    if video.days_since_last_upload is None:
        return video.with_fixed_gap(t)
    start = start if start.tzinfo else start.replace(tzinfo=timezone.utc)
    waited = max((t - start).total_seconds() / 86400.0, 0.0)
    return replace(video, days_since_last_upload=float(video.days_since_last_upload) + waited)


MAX_CALENDAR_VIDEOS = 8  # the exact search below grows as 2^n
# Step 2 scores every (video, day, previous video, previous day) pair: n^2 x days^2 inputs.
# 60 days of 8 videos is ~200k predictions; a year would be millions.
MAX_CALENDAR_DAYS = 60


def calendar(
    predictor: Predictor,
    videos: list[VideoInput],
    *,
    timezone_name: str = "UTC",
    days: int = 14,
    min_gap_days: int = 1,
    last_upload: datetime | None = None,
    start: datetime | None = None,
) -> pd.DataFrame:
    """Plan when to publish several videos: order, spacing and hour, for the most total views.

    Unlike :func:`schedule`, the gap between uploads is part of the prediction (the model's
    days-since-last-upload feature): each video is scored with the gap from the upload before it
    in the calendar, the first one with the gap from ``last_upload`` (the channel's latest
    video; one already scheduled for later works too: the plan starts after it). Uploads,
    that one included, are at least ``min_gap_days`` calendar days apart. The search is exact
    (dynamic programming over which videos are placed and which video went out last, on
    which day), so every gap is measured between the two uploads' scheduled times; up to
    :data:`MAX_CALENDAR_VIDEOS` videos. Hours are each video's best hour on each day.
    """
    n = len(videos)
    if not n:
        raise ValueError("no videos to plan")
    if n > MAX_CALENDAR_VIDEOS:
        raise ValueError(f"plan at most {MAX_CALENDAR_VIDEOS} videos at once")
    if min_gap_days < 1:
        raise ValueError("min_gap_days must be at least 1")
    n_days = max(days, (n - 1) * min_gap_days + 1)
    if n_days > MAX_CALENDAR_DAYS:
        raise ValueError(
            f"plan over at most {MAX_CALENDAR_DAYS} days ({n} videos at least {min_gap_days} "
            f"days apart need {n_days}); plan the first few videos, then the rest later"
        )
    now = start or datetime.now(timezone.utc)
    if now.tzinfo is None:  # a naive start is local time, as publish_times reads it
        from zoneinfo import ZoneInfo

        now = now.replace(tzinfo=ZoneInfo(timezone_name))
    if last_upload is not None and last_upload.tzinfo is None:  # a local time, like the plan
        from zoneinfo import ZoneInfo

        last_upload = last_upload.replace(tzinfo=ZoneInfo(timezone_name))

    # 1. each video's best hour on each day (gap as given in the video itself)
    weeks = -(-n_days // 7)
    slots = []  # slots[i][d] = (published_at, weekday, hour)
    for video in videos:
        grid = predictor.publish_times(video, timezone_name, start=now, days=7 * weeks)
        grid = grid.sort_values("published_at").reset_index(drop=True)
        dates = grid["published_at"].map(lambda t: t.date())
        grid["day"] = [(d - dates.iloc[0]).days for d in dates]
        grid = grid[grid["day"] < n_days]
        best = grid.loc[grid.groupby("day")["median"].idxmax()].set_index("day")
        slots.append({d: (r.published_at, r.weekday, int(r.hour)) for d, r in best.iterrows()})
    days_with_slots = sorted(set.intersection(*(set(s) for s in slots)))

    # 2. score every (video j on day e, after video k on day d) pair in one batch, with the gap
    # measured between the two scheduled times
    days_ = days_with_slots
    nd = len(days_)

    def when(i: int, di: int) -> datetime:
        return slots[i][days_[di]][0]

    def gap(t: datetime, prev: datetime) -> float:
        return (t - prev).total_seconds() / 86400

    keys, inputs = [], []
    for j, video in enumerate(videos):
        # ages and counts as of the plan's start, as step 1 read them (not the real clock)
        video = video if video.as_of is not None else replace(video, as_of=now)
        for e in range(nd):
            t = when(j, e)
            # a gap given outright is the gap as of the plan's start: it grows with the wait,
            # as schedule reads it (else waiting would cost nothing)
            first = (
                gap(t, last_upload) if last_upload is not None
                else None if video.days_since_last_upload is None
                else float(video.days_since_last_upload) + max(gap(t, now), 0.0)
            )  # fmt: skip
            if last_upload is not None and (t.date() - last_upload.astimezone(t.tzinfo).date()
                                            ).days < min_gap_days:  # fmt: skip
                continue  # spaced from the channel's last (or already scheduled) upload too
            keys.append((j, e, -1, -1))
            inputs.append(replace(video, published_at=t, days_since_last_upload=first))
            for k in range(n):
                if k == j:
                    continue
                for d in range(nd):
                    if days_[e] - days_[d] >= min_gap_days:
                        g = gap(t, when(k, d))
                        keys.append((j, e, k, d))
                        inputs.append(replace(video, published_at=t, days_since_last_upload=g))
    if not inputs:
        raise ValueError(f"no day in the {n_days} days is {min_gap_days}+ days after the last "
                         "upload; plan over more days")  # fmt: skip
    preds = predictor.predict(inputs)
    pred_of = dict(zip(keys, preds, strict=True))
    first_score = np.full((n, nd), -np.inf)
    pair_score = np.full((n, nd, n, nd), -np.inf)  # [j, e, k, d]
    for (j, e, k, d), p in pred_of.items():
        if k < 0:
            first_score[j, e] = p.median
        else:
            pair_score[j, e, k, d] = p.median

    # 3. exact search over (videos placed, last day, last video): most total views
    size = 1 << n
    best = np.full((size, nd, n), -np.inf)
    back = np.full((size, nd, n, 2), -1, dtype=np.int64)  # previous (day, video)
    for j in range(n):
        best[1 << j, :, j] = first_score[j]
    bits = np.array([1 << j for j in range(n)])
    for mask in range(1, size):
        free = (mask & bits) == 0
        if not free.any():
            continue
        for d, k in zip(*np.nonzero(np.isfinite(best[mask])), strict=True):
            cand = best[mask, d, k] + pair_score[:, :, k, d]  # [j, e]
            cand[~free] = -np.inf
            for j in np.flatnonzero(free):
                nxt = mask | (1 << j)
                better = cand[j] > best[nxt, :, j]
                if better.any():
                    best[nxt, better, j] = cand[j, better]
                    back[nxt, better, j] = (d, k)
    full = size - 1
    if not np.isfinite(best[full]).any():
        raise ValueError("not enough days for these videos at this spacing; raise --days")
    d, k = np.unravel_index(np.argmax(best[full]), best[full].shape)
    chosen, mask = [], full
    while k >= 0:
        pd_, pk = back[mask, d, k]
        chosen.append((int(k), int(d), int(pk), int(pd_)))
        mask &= ~(1 << int(k))
        d, k = pd_, pk
    rows = []
    for j, e, k, d in reversed(chosen):
        p = pred_of[(j, e, k, d) if k >= 0 else (j, e, -1, -1)]
        t, weekday, hour = slots[j][days_[e]]
        if k >= 0:
            gap_days = gap(t, when(k, d))
        else:
            gap_days = gap(t, last_upload) if last_upload is not None else np.nan
        rows.append({"title": videos[j].title, "published_at": t, "weekday": weekday,
                     "hour": hour, "gap_days": gap_days, "low": p.low, "median": p.median,
                     "high": p.high})  # fmt: skip
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- thumbnail tips

# (name, [(PIL.ImageEnhance class name, factor), ...])
THUMBNAIL_EDITS: list[tuple[str, list[tuple[str, float]]]] = [
    ("brighter", [("Brightness", 1.25)]),
    ("darker", [("Brightness", 0.8)]),
    ("more contrast", [("Contrast", 1.3)]),
    ("less contrast", [("Contrast", 0.8)]),
    ("more saturated", [("Color", 1.4)]),
    ("less saturated", [("Color", 0.7)]),
    ("sharper", [("Sharpness", 2.0)]),
    ("brighter, more contrast and saturation",
     [("Brightness", 1.2), ("Contrast", 1.25), ("Color", 1.3)]),
]  # fmt: skip


def thumbnail_tips(
    predictor: Predictor, video: VideoInput, thumbnail: str | Path, out_dir: str | Path
) -> pd.DataFrame:
    """Try simple edits of one thumbnail and rank them against the original.

    Each edit is written to ``out_dir`` as a JPEG, so the best one can be kept. The model has
    learned which thumbnails tend to go with more views on the data it was trained on; that
    is a correlation, so treat a small gain as a hint, not a promise.
    """
    from PIL import Image, ImageEnhance, ImageOps

    if not predictor.features.uses_thumbnails:
        raise ValueError("this model was trained without thumbnails")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(thumbnail) as img:
        # upright, as the encoders read the original (a phone photo's EXIF orientation):
        # the edits are saved without the tag, so they'd be scored and shown sideways
        original = ImageOps.exif_transpose(img).convert("RGB")
    paths = {"original": str(thumbnail)}
    for name, steps in THUMBNAIL_EDITS:
        edited = original
        for enhancer, factor in steps:
            edited = getattr(ImageEnhance, enhancer)(edited).enhance(factor)
        path = out_dir / f"{Path(thumbnail).stem}-{name.replace(' ', '-').replace(',', '')}.jpg"
        edited.save(path, quality=92)
        paths[name] = str(path)
    ranked = predictor.compare_thumbnails(video, list(paths.values()))
    by_path = {p: name for name, p in paths.items()}
    base = float(ranked.loc[ranked["thumbnail"] == str(thumbnail), "median"].iloc[0])
    return ranked.assign(
        edit=ranked["thumbnail"].map(by_path), vs_original=ranked["median"] / base
    )[["edit", "median", "low", "high", "vs_original", "thumbnail"]]


# --------------------------------------------------------------------------- plan review

# Ages at which a recorded plan keeps its predicted range, so a review can score the plan as
# it was made, even after the model is retrained on the very video it was planning.
PLAN_TRAJECTORY_DAYS = (1 / 24, 0.25, 1, 2, 3, 5, 7, 10, 14, 21, 30, 60, 90, 180, 365, 730)


def record_plan(
    store: Any,
    plan: Plan,
    *,
    predictor: Predictor | None = None,
    channel_id: str | None = None,
    model: str = "",
) -> int:
    """Save a plan so `review_plans` can later compare it with what the video really did.

    With ``predictor`` the plan's whole predicted trajectory is stored too, and reviews use it
    instead of re-predicting with whatever model is current.
    """
    if plan.target != "views":  # reviews compare real views with the predicted range
        raise ValueError(
            f"only plans for views can be recorded (this one predicts {plan.target}); make it "
            "with a views model"
        )
    p = plan.best_prediction
    best = plan.best
    if plan.best_as_published is not None:
        best = plan.best_as_published  # reviewed against what the video will really have
        if predictor is not None:
            p = predictor.predict(best)[0]
    if best.thumbnail_path:  # a review may run from another folder
        best = replace(best, thumbnail_path=str(Path(best.thumbnail_path).resolve()))
    trajectory = None
    if predictor is not None:
        traj = predictor.trajectory(best, PLAN_TRAJECTORY_DAYS)
        trajectory = json.dumps({k: [float(x) for x in traj[k]] for k in traj.columns})
    return store.add_plan({
        "created_at": datetime.now(timezone.utc).isoformat(),
        "channel_id": channel_id,
        "draft_title": plan.draft.title,
        "video_json": best.to_json(),
        "trajectory_json": trajectory,
        "age_days": best.age_days,
        "predicted_low": p.low, "predicted_median": p.median, "predicted_high": p.high,
        "model": model,
    })  # fmt: skip


def _norm_title(title: str) -> str:
    return " ".join("".join(c for c in str(title).casefold() if c.isalnum() or c.isspace()).split())


def _missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and np.isnan(value))  # NULL reads as NaN


def link_plans(store: Any, latest: pd.DataFrame) -> int:
    """Link unlinked plans to stored videos with the same title (case and punctuation
    ignored), published after the plan was made, on the plan's channel if it has one.

    ``latest`` has one row per video (``load_dataset(all_snapshots=False)``). Returns how many
    plans were linked.
    """
    plans = store.plans()
    titles = latest.assign(_t=latest["title"].map(_norm_title))
    taken = set(plans["video_id"].dropna())
    linked = 0
    for row in plans[plans["video_id"].isna()].itertuples():
        planned = VideoInput.from_json(row.video_json)
        wanted = {_norm_title(planned.title), _norm_title(row.draft_title)} - {""}
        if not wanted:  # emoji- or punctuation-only titles would match any such video
            continue
        made = pd.Timestamp(row.created_at)
        after = titles["published_at"] >= made - pd.Timedelta(days=1)
        cand = titles[titles["_t"].isin(wanted) & after & ~titles["video_id"].isin(taken)]
        if not _missing(row.channel_id):
            cand = cand[cand["channel_id"] == row.channel_id]
        if len(cand):
            video_id = cand.sort_values("published_at")["video_id"].iloc[0]
            store.link_plan(int(row.plan_id), video_id)
            taken.add(video_id)
            linked += 1
    return linked


def _interpolate(trajectory: dict, age: float) -> tuple[float, float, float]:
    """The stored range at ``age`` days (log-log interpolation, clamped to the stored ages)."""
    days = np.log(np.asarray(trajectory["days"], dtype=float))
    at = float(np.clip(np.log(age), days[0], days[-1]))
    return tuple(  # type: ignore[return-value]
        float(np.expm1(np.interp(at, days, np.log1p(np.asarray(trajectory[k], dtype=float)))))
        for k in ("low", "median", "high")
    )


def review_plans(predictor: Predictor | None, store: Any, latest: pd.DataFrame) -> pd.DataFrame:
    """For each plan linked to a published video: the video's latest views against the range
    the plan predicted for that age.

    Plans recorded with their trajectory are scored on it (``source`` "when planned"). Older
    plans are re-predicted with ``predictor`` ("current model"); that model may have been
    trained on the video itself, which flatters it. ``followed`` says whether the video went
    out with the recommended title.
    """
    if predictor is not None and predictor.target != "views":
        raise ValueError(f"reviewing plans needs a views model, not {predictor.target}")
    link_plans(store, latest)
    plans = store.plans()
    by_id = latest.set_index("video_id")
    rows, to_predict = [], []
    for row in plans.itertuples():
        planned = VideoInput.from_json(row.video_json)
        video_id = None if _missing(row.video_id) else row.video_id
        out = {"plan_id": int(row.plan_id), "title": planned.title, "video_id": video_id,
               "age_days": None, "views": None, "predicted": None, "low": None, "high": None,
               "vs_predicted": None, "followed": None, "source": None,
               "status": "not published yet"}  # fmt: skip
        if video_id is not None and video_id not in by_id.index:
            out["status"] = "linked, not collected yet"
        elif video_id is not None:
            v = by_id.loc[video_id]
            age = max((v["fetched_at"] - v["published_at"]).total_seconds() / 86400, 1 / 24)
            out |= {"age_days": age, "views": float(v["views"]),
                    "followed": _norm_title(v["title"]) == _norm_title(planned.title)}  # fmt: skip
            trajectory = getattr(row, "trajectory_json", None)
            if not _missing(trajectory):
                out |= dict(zip(("low", "predicted", "high"),
                                _interpolate(json.loads(trajectory), age), strict=True),
                            source="when planned")  # fmt: skip
            elif predictor is not None:
                # the plan's recent uploads are as of when it was made, not today
                made = planned.as_of or pd.Timestamp(row.created_at).to_pydatetime()
                at_age = replace(planned, age_days=age, as_of=made,
                                 published_at=v["published_at"].to_pydatetime())  # fmt: skip
                to_predict.append((len(rows), at_age))
            else:
                out["status"] = "needs a model to review"
        rows.append(out)
    if to_predict:  # one batch for every plan without a stored trajectory
        preds = predictor.predict([v for _, v in to_predict])
        for (i, _), pred in zip(to_predict, preds, strict=True):
            rows[i] |= {"low": pred.low, "predicted": pred.median, "high": pred.high,
                        "source": "current model"}  # fmt: skip
    for out in rows:
        if out["predicted"] is not None:
            actual = out["views"]
            out["vs_predicted"] = (actual + 1) / (out["predicted"] + 1)
            out["status"] = ("above the range" if actual > out["high"] else
                             "below the range" if actual < out["low"] else
                             "within the range")  # fmt: skip
    return pd.DataFrame(rows)


def summarise_review(table: pd.DataFrame) -> dict[str, Any]:
    """Counts and calibration of a `review_plans` table."""
    done = table.dropna(subset=["predicted"]) if len(table) else table
    return {
        "plans": len(table),
        "reviewed": len(done),
        "within_range": float((done["status"] == "within the range").mean()) if len(done) else None,
        "typical_ratio": float(done["vs_predicted"].median()) if len(done) else None,
    }
