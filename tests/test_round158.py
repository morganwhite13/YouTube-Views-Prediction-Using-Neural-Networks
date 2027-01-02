"""Round 158: the planner. A draft dated later today isn't told to publish at an hour
already gone; the calendar grows a gap given outright with the wait; schedule reads a naive
start in its time zone; the thumbnail-text-vs-title effect is credited to the lever that
changed."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pandas as pd

import ytviews.planner as planner
from ytviews.planner import Plan, calendar, make_plan, schedule
from ytviews.predictor import Predictor, VideoInput

VIDEO = VideoInput(title="I Survived 100 Days in Minecraft", subscribers=100_000, category_id="20")


def test_a_draft_dated_later_today_gets_no_slot_already_gone(trained):
    p = Predictor.load(trained[0])
    now = datetime(2027, 1, 5, 14, 0, tzinfo=timezone.utc)
    draft = replace(VIDEO, published_at=now + timedelta(hours=4), as_of=now)
    plan = make_plan(p, draft, timezone_name="UTC")
    assert (plan.slots["published_at"] > pd.Timestamp(now)).all()  # was: 00:00-13:00 too
    assert plan.best.published_at is None or plan.best.published_at > now


def test_the_calendar_grows_a_gap_given_outright_with_the_wait(trained, monkeypatch):
    p = Predictor.load(trained[0])
    seen = []
    real = Predictor.predict

    def spy(self, videos, *a, **k):
        seen.append(list(videos) if isinstance(videos, list) else [videos])
        return real(self, videos, *a, **k)

    monkeypatch.setattr(Predictor, "predict", spy)
    start = datetime(2027, 1, 4, 0, 0, tzinfo=timezone.utc)
    calendar(p, [replace(VIDEO, days_since_last_upload=2.0)], days=7, start=start)
    # the last batch scores each day's best slot (the hour grid before it keeps the gap
    # fixed on purpose: it only compares hours within a day)
    late = [v for v in seen[-1] if v.published_at > start + timedelta(days=5)]
    assert late and all(v.days_since_last_upload > 5 for v in late)  # was: 2 on every day


def test_schedule_reads_a_naive_start_in_its_time_zone(trained, monkeypatch):
    p = Predictor.load(trained[0])
    seen = []
    real = planner._gap_at

    def spy(video, t, start):
        seen.append(start)
        return real(video, t, start)

    monkeypatch.setattr(planner, "_gap_at", spy)
    schedule(p, [replace(VIDEO, days_since_last_upload=3.0)], timezone_name="America/Los_Angeles",
             days=2, start=datetime(2027, 1, 5, 9))  # fmt: skip
    assert seen and seen[0].utcoffset() == timedelta(hours=-8)  # was naive: read as UTC


def test_a_thumbnail_only_change_gets_the_thumbnail_text_credit():
    effects = pd.DataFrame({"group": ["thumbnail", "thumbnail text vs title"],
                            "log_effect": [0.1, 0.05]})  # fmt: skip
    draft = replace(VIDEO, thumbnail_path="a.png")
    best = replace(draft, thumbnail_path="b.png")
    plan = SimpleNamespace(uplift_explanation=SimpleNamespace(effects=effects), draft=draft,
                           best=best, skip_cost={"thumbnail": 1.1})  # fmt: skip
    out = Plan.uplift_by_lever(plan)
    assert list(out["lever"]) == ["thumbnail"]  # was: a "title" row too, title unchanged
