"""Round 112: the schedule scores each day with its own gap and maximises total views; a
calendar with no day left says so; a plan reads a naive publish time as local."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from ytviews.planner import calendar, make_plan, schedule
from ytviews.predictor import Predictor, VideoInput

NOW = datetime(2031, 3, 3, 12, tzinfo=timezone.utc)
VIDEO = VideoInput(title="minecraft hardcore", subscribers=50_000, category_id="20",
                   recent_video_views=[9e3, 7e3], recent_video_age_days=[1, 8],
                   as_of=NOW)  # fmt: skip


@pytest.fixture(scope="module")
def predictor(trained):
    return Predictor.load(trained[0])


def test_each_scheduled_day_has_its_own_gap(predictor, monkeypatch):
    seen = []
    real = predictor.predict

    def predict(videos):
        seen.extend(videos)
        return real(videos)

    monkeypatch.setattr(predictor, "predict", predict)
    out = schedule(predictor, [VIDEO], days=5, start=NOW)
    slot = out.iloc[0]["published_at"]
    gaps = {v.days_since_last_upload for v in seen if v.published_at == slot}
    waited = (slot - NOW).total_seconds() / 86400
    assert any(g == pytest.approx(1 + waited, abs=0.01) for g in gaps)  # was day 0's gap


def test_the_schedule_maximises_total_views(predictor, monkeypatch):
    from types import SimpleNamespace

    def predict(videos):  # big: 1000 on day 0, 500 later; small: 10 on day 0, 1 later
        out = []
        for v in videos:
            day0 = (v.published_at - NOW).days < 1
            big = v.title == "big"
            out.append(SimpleNamespace(median=(1000 if day0 else 500) if big else
                                       (10 if day0 else 1), low=0, high=0))  # fmt: skip
        return out

    monkeypatch.setattr(predictor, "predict", predict)
    videos = [replace(VIDEO, title="big"), replace(VIDEO, title="small")]
    out = schedule(predictor, videos, days=2, start=NOW).set_index("title")
    assert out.loc["big", "median"] == 1000  # the log-sum put "small" first: 510 in all


def test_a_calendar_with_no_day_left_says_so(predictor):
    with pytest.raises(ValueError, match="no day"):
        calendar(predictor, [VIDEO], days=3, start=NOW, last_upload=NOW + timedelta(days=30))


def test_a_naive_publish_time_is_local_to_the_plan(predictor):
    naive = replace(VIDEO, published_at=datetime(2031, 3, 5, 18))
    plan = make_plan(predictor, naive, timezone_name="America/New_York")
    assert plan.draft.published_at.utcoffset() == timedelta(hours=-5)  # was UTC
