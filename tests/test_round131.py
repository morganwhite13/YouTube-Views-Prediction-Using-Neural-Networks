"""Round 131: the publish-time finder starts at the next hour (today counts); `when` shows each
slot's date and its prediction as published, and says when the slots are within the noise;
`schedule` grows a given gap with the wait; a draft dated weeks ahead is planned in its week."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pandas as pd
from typer.testing import CliRunner

from ytviews.cli import app
from ytviews.planner import make_plan, schedule
from ytviews.predictor import Predictor, VideoInput

VIDEO = VideoInput(title="I Survived 100 Days in Minecraft", subscribers=100_000, category_id="20")


def test_the_grid_starts_at_the_next_hour(trained):
    p = Predictor.load(trained[0])
    start = datetime(2026, 3, 2, 0, 30, tzinfo=timezone.utc)  # a Monday, just after midnight
    grid = p.publish_times(VIDEO, "UTC", start=start)
    first = grid["published_at"].min()
    assert first == pd.Timestamp("2026-03-02 01:00", tz="UTC")  # was Tuesday 00:00
    assert len(grid) == 168 and grid[["weekday", "hour"]].drop_duplicates().shape[0] == 168


def test_when_shows_dates_and_predictions_as_published(trained):
    # the inputs `when --recent-views 50000` builds (views, no ages): with an age the test's
    # grid and the command's could rank near-tied slots differently at some times of day
    recent = VideoInput(**{**VIDEO.__dict__, "recent_video_views": [50_000]})
    p = Predictor.load(trained[0])
    now = datetime.now(timezone.utc)
    grid = p.publish_times(replace(recent, as_of=now), "UTC")
    t = grid.loc[grid["median"].idxmax(), "published_at"]
    as_published = p.predict(replace(recent.with_fixed_gap(t), published_at=t, as_of=now))[0]
    out = runner_when(trained, ["--recent-views", "50000"])
    assert f"{t:%a %d %b}" in out  # a date, not just "Monday"
    assert "x." in out and ("ties" in out or "barely matters" in out or "worst" in out)
    assert as_published.median > 0


def runner_when(trained, extra):
    args = ["when", "--title", VIDEO.title, "--subscribers", "100000", "--category", "20"]
    res = CliRunner().invoke(app, [*args, "--model", str(trained[0]), *extra])
    assert res.exit_code == 0, res.output
    return res.output


def test_schedule_grows_a_given_gap_with_the_wait(trained, monkeypatch):
    p = Predictor.load(trained[0])
    seen = []
    real = p.predict

    def spy(videos):
        seen.extend(videos if isinstance(videos, list) else [videos])
        return real(videos)

    monkeypatch.setattr(p, "predict", spy)
    video = replace(VIDEO, days_since_last_upload=1.0)
    start = datetime(2026, 3, 2, 12, 0, tzinfo=timezone.utc)
    schedule(p, [video], days=7, start=start)
    gaps = {round(v.days_since_last_upload) for v in seen if v.published_at is not None
            and v.published_at - start > timedelta(days=5)}  # fmt: skip
    assert max(gaps) >= 6  # the days are re-scored with the wait; was 1 on every day


def test_a_draft_dated_weeks_ahead_is_planned_in_its_week(trained):
    p = Predictor.load(trained[0])
    ahead = datetime.now(timezone.utc) + timedelta(days=21)
    plan = make_plan(p, replace(VIDEO, published_at=ahead))
    slots = plan.slots["published_at"]
    assert slots.min() >= pd.Timestamp(ahead.date(), tz="UTC")  # was the coming week
