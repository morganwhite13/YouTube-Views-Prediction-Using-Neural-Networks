"""Round 69: the upload calendar, channel report and competitor comparison."""

import re
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
from test_calendar import START, GapModel  # noqa: E402

from ytviews import channel_report as cr
from ytviews.channel_report import current_subscribers, next_video
from ytviews.planner import calendar
from ytviews.predictor import Prediction, Predictor, VideoInput


def test_the_newest_channel_snapshot_wins_over_rows_without_a_channel_time():
    df = pd.DataFrame({
        "subscribers_at_fetch": [12e3, 85e3, 60e3],
        "channel_fetched_at": pd.to_datetime([None, "2026-06-01", "2026-01-01"], utc=True),
        "fetched_at": pd.to_datetime(["2025-01-01", "2026-06-01", "2026-01-01"], utc=True),
    })  # fmt: skip
    assert current_subscribers(df) == 85e3


def test_the_next_video_counts_the_gap_up_to_now_not_the_last_fetch():
    df = pd.DataFrame({
        "title": ["a", "b"], "category_id": "20", "duration_s": 600.0, "views": 1000.0,
        "published_at": pd.to_datetime(["2026-01-01", "2026-01-29"], utc=True),
        "fetched_at": pd.to_datetime(["2026-01-31", "2026-01-31"], utc=True),
        "subscribers": 1e4,
    })  # fmt: skip
    now = pd.Timestamp("2026-03-02", tz="UTC").to_pydatetime()
    video = next_video(df, now=now)
    # views and ages as of the snapshot (round 87); the wait from it still counts
    assert video.recent_video_age_days[0] == pytest.approx(2.0)
    gap = video._gap_days(now, video._now())
    assert gap == pytest.approx(32.0)  # the newest upload, 32 days before "now"


def test_a_small_channel_lists_no_video_as_both_a_win_and_a_miss(
    trained, synthetic_df, monkeypatch
):
    p = Predictor.load(trained[0])
    channel = synthetic_df["channel_id"].iloc[0]
    real = cr.outliers
    monkeypatch.setattr(cr, "outliers", lambda *a, **k: real(*a, **k).head(4))
    page = cr.channel_report_html(p, synthetic_df, channel, top=5)
    wins = page.split("<h2>Biggest wins</h2>")[1].split("<h2>Biggest misses</h2>")[0]
    misses = page.split("<h2>Biggest misses</h2>")[1].split("</section>")[0]
    rows = lambda s: re.findall(r'<td class="t">(.*?)</td>', s)  # noqa: E731
    assert len(rows(wins)) + len(rows(misses)) == 4


def test_a_channel_with_no_model_score_is_not_told_it_does_as_well():
    from ytviews.competitors import style_hints

    raw = pd.DataFrame({"mine": [np.nan], "other": [2.0]}, index=["vs model (median)"])
    hints = style_hints(raw, "mine", ["other"])
    assert "does as well" not in hints[0] and "couldn't be scored" in hints[0]


def test_the_calendar_keeps_the_minimum_gap_from_the_last_upload():
    videos = [VideoInput(title="a", subscribers=1000)]
    plan = calendar(GapModel(), videos, days=7, min_gap_days=3, last_upload=START, start=START)
    assert (plan["published_at"].iloc[0].date() - START.date()).days >= 3
    scheduled = START + timedelta(days=5)  # a video already scheduled: plan after it
    plan = calendar(GapModel(), videos, days=14, last_upload=scheduled, start=START)
    assert plan["published_at"].iloc[0] > scheduled and plan["gap_days"].iloc[0] > 0


class OrderModel(GapModel):
    """First up (a long gap since the last upload): a 1000, b 3000; second: a 100, b 1000.
    a then b totals 2000 views, b then a 3100; the product of views prefers a then b."""

    def predict(self, videos):
        out = []
        for v in videos:
            first = (v.days_since_last_upload or 0) >= 20
            m = {("a", True): 1000.0, ("a", False): 100.0,
                 ("b", True): 3000.0, ("b", False): 1000.0}[(v.title, first)]  # fmt: skip
            out.append(Prediction(m / 2, m, m * 2, 0.8))
        return out


def test_the_calendar_maximises_total_views_not_their_product():
    videos = [VideoInput(title="a", subscribers=1), VideoInput(title="b", subscribers=1)]
    plan = calendar(OrderModel(), videos, days=4, start=START, last_upload=START - timedelta(30))
    assert list(plan["title"]) == ["b", "a"] and plan["median"].sum() == pytest.approx(3100.0)
