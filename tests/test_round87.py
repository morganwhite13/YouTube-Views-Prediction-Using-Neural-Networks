"""Round 87: the channel report reads a stale store as it was, and batch CSVs take as_of."""

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from ytviews.analysis import predict_table
from ytviews.channel_report import channel_report_html, live_uploads, next_video
from ytviews.features import history_from_recent
from ytviews.predictor import Predictor
from ytviews.store import VideoStore


@pytest.fixture(scope="module")
def predictor(trained):
    return Predictor.load(trained[0])


def _channel(refreshed: str, now: str):
    df = pd.DataFrame({
        "title": [f"v{i}" for i in range(10)], "category_id": "20", "duration_s": 600.0,
        "views": 5000.0, "subscribers": 1e4, "channel_video_count": 40.0,
        "channel_views": 4e5,
        "published_at": pd.date_range(end=pd.Timestamp(refreshed, tz="UTC")
                                      - pd.Timedelta(days=1), periods=10, freq="D"),
        "fetched_at": pd.Timestamp(refreshed, tz="UTC"),
    })  # fmt: skip
    return df, pd.Timestamp(now, tz="UTC").to_pydatetime()


def test_a_stale_channel_pairs_its_views_with_their_age_at_the_snapshot():
    df, now = _channel("2026-01-31", "2026-04-01")  # refreshed two months ago
    video = next_video(df, now=now)
    hist = history_from_recent(video.recent_video_views, video.recent_video_age_days)
    # uploads 1-10 days old when they had 5000 views; was read as 61-70 days
    assert np.expm1(hist["hist_log_age"]) < 11
    assert video._gap_days(now, video._now()) == pytest.approx(61.0, abs=0.01)  # Jan 30 to Apr 1


def test_the_next_video_carries_the_channel_size():
    df, now = _channel("2026-01-31", "2026-02-01")
    video = next_video(df, now=now)
    assert video.channel_video_count == 40.0 and video.channel_total_views == 4e5
    assert np.isfinite(video.to_row()["channel_avg_views"])  # was NaN: "missing" pattern


def test_a_store_not_refreshed_for_months_lists_nothing_as_still_growing(predictor,
                                                                        synthetic_db):  # fmt: skip
    with VideoStore(synthetic_db) as store:
        df = store.load_dataset(all_snapshots=False)
    age = (df["fetched_at"] - df["published_at"]).dt.total_seconds() / 86400
    channel = df[age < 14]["channel_id"].value_counts().index[0]
    then = df["fetched_at"].max().to_pydatetime()
    assert not live_uploads(predictor, df, channel, now=then).empty
    later = (df["fetched_at"].max() + pd.Timedelta(days=60)).to_pydatetime()
    assert live_uploads(predictor, df, channel, now=later).empty
    assert "Still growing" not in channel_report_html(predictor, df, channel, now=later)


def test_the_report_flags_in_sample_videos_without_a_refit(predictor, synthetic_db):
    with VideoStore(synthetic_db) as store:
        df = store.load_dataset(all_snapshots=True)
    channel = df["channel_id"].iloc[0]
    meta = dict(predictor.meta, trained_on="train split",
                created_at=datetime.now(timezone.utc).isoformat())  # fmt: skip
    p = type(predictor)(predictor.features, predictor.regressor, meta)
    note = "trained on these videos"
    assert note in channel_report_html(p, df, channel)  # was left out without a refit
    later = df.assign(fetched_at=pd.Timestamp("2099-01-01", tz="UTC"))
    assert note not in channel_report_html(p, later, channel)  # fetched after it was made


def test_a_batch_csv_can_give_as_of(predictor):
    table = pd.DataFrame({"title": ["My video"], "as_of": ["2026-12-01"],
                          "published_at": ["2026-12-03"]})  # fmt: skip
    out = predict_table(predictor, table)  # was ValueError: could not convert to float
    assert len(out) == 1
