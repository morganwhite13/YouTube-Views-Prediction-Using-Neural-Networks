"""Round 88: plans and calendars count from when they were made; the channel grid survives
partial refreshes and naive times."""

import shutil
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from ytviews.channel_report import live_uploads, next_video
from ytviews.planner import calendar, make_plan, record_plan, review_plans
from ytviews.predictor import Predictor, VideoInput
from ytviews.store import VideoStore


@pytest.fixture(scope="module")
def predictor(trained):
    return Predictor.load(trained[0])


def test_a_plan_without_a_trajectory_is_reviewed_with_the_channel_as_it_was(predictor,
                                                                           synthetic_db,
                                                                           tmp_path):  # fmt: skip
    db = tmp_path / "plans.db"
    shutil.copy(synthetic_db, db)
    with VideoStore(db) as store:
        latest = store.load_dataset(all_snapshots=False)
        video = latest.sort_values("published_at").iloc[-1]
        draft = VideoInput(title=video["title"].lower() + "!", subscribers=50_000,
                           category_id=str(video["category_id"]), channel_video_count=40,
                           channel_total_views=2e6, recent_video_views=[9e3, 7e3, 8e3],
                           recent_video_age_days=[3, 10, 17])  # fmt: skip
        pid = record_plan(store, make_plan(predictor, draft))  # no trajectory stored
        made = video["published_at"] - pd.Timedelta(days=1)
        store.conn.execute("UPDATE plans SET created_at = ?", (made.isoformat(),))
        store.conn.commit()
        row = review_plans(predictor, store, latest).set_index("plan_id").loc[pid]
        plan_video = VideoInput.from_json(store.plans().set_index("plan_id").loc[pid,
                                          "video_json"])  # fmt: skip
    age = max((video["fetched_at"] - video["published_at"]).total_seconds() / 86400, 1 / 24)
    expect = predictor.predict(
        replace(
            plan_video,
            age_days=age,
            as_of=made.to_pydatetime(),
            published_at=video["published_at"].to_pydatetime(),
        )
    )[0]
    assert row["predicted"] == pytest.approx(expect.median)  # its uploads were dropped before


def test_a_calendar_from_an_earlier_start_counts_from_that_start(predictor, monkeypatch):
    start = datetime.now(timezone.utc) - timedelta(days=30)
    video = VideoInput(title="Plan", subscribers=50_000, recent_video_views=[9e3, 8e3],
                       recent_video_age_days=[2, 9], channel_video_count=40)  # fmt: skip
    seen = []
    real = Predictor.predict

    def spy(self, videos):
        seen.extend(videos if isinstance(videos, list) else [videos])
        return real(self, videos)

    monkeypatch.setattr(Predictor, "predict", spy)
    calendar(predictor, [video, replace(video, title="Two")], days=5, start=start)
    assert seen and all(abs((v._now() - start).total_seconds()) < 1 for v in seen)


def test_a_calendar_over_a_year_is_refused_not_left_running(predictor):
    with pytest.raises(ValueError, match="at most 60 days"):
        calendar(predictor, [VideoInput(title="A"), VideoInput(title="B")], days=365)


def test_a_partial_refresh_ages_each_upload_at_its_own_snapshot():
    end = pd.Timestamp("2026-04-01", tz="UTC")
    pub = pd.date_range(end=end - pd.Timedelta(days=62), periods=9, freq="D").append(
        pd.DatetimeIndex([end - pd.Timedelta(days=2)]))  # fmt: skip
    fetched = [end - pd.Timedelta(days=50)] * 9 + [end]  # only the newest was refreshed
    df = pd.DataFrame({"title": [f"v{i}" for i in range(10)], "category_id": "20",
                       "duration_s": 600.0, "views": 5000.0, "subscribers": 1e4,
                       "published_at": pub, "fetched_at": fetched})  # fmt: skip
    video = next_video(df, now=end.to_pydatetime())
    ages = np.array(video.recent_video_age_days)
    assert ages[0] == pytest.approx(2.0)  # the newest, as of its snapshot
    # published 62-70 days before the end, read 50 days before it: 12-20 days old then
    assert ages[1:] == pytest.approx(np.arange(12.0, 21.0))  # were read as 62-70
    assert video._gap_days(end.to_pydatetime(), video._now()) == pytest.approx(2.0)


def test_live_uploads_take_a_naive_now(predictor, synthetic_db):
    with VideoStore(synthetic_db) as store:
        df = store.load_dataset(all_snapshots=False)
    age = (df["fetched_at"] - df["published_at"]).dt.total_seconds() / 86400
    channel = df[age < 14]["channel_id"].value_counts().index[0]
    naive = df["fetched_at"].max().tz_convert("UTC").tz_localize(None).to_pydatetime()
    assert not live_uploads(predictor, df, channel, now=naive).empty  # was a TypeError
