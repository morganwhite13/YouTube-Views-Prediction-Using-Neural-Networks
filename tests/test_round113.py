"""Round 113: the competitor table says when each channel was measured, how long since its
last upload and at what age its views were counted; the digest keeps the channel snapshot
taken in the same run as its videos."""

import pandas as pd

from ytviews.competitors import _channel_metrics
from ytviews.digest import weekly_digest
from ytviews.predictor import Predictor


def _busiest(df):
    return df["channel_id"].value_counts().index[0]


def test_competitor_rows_say_when_and_at_what_age(trained, synthetic_df):
    p = Predictor.load(trained[0])
    latest = synthetic_df.sort_values("fetched_at").drop_duplicates("video_id", keep="last")
    channel = _busiest(latest)
    m = _channel_metrics(p, latest, channel, synthetic_df)
    rows = latest[latest["channel_id"] == channel]
    measured = max(rows["fetched_at"].max(), rows["channel_fetched_at"].max())
    assert m["measured on"] == f"{measured:%Y-%m-%d}"
    last = rows["published_at"].max()
    assert abs(m["days since last upload"] - (measured - last).total_seconds() / 86400) < 1e-6
    assert m["views measured at (days old)"] > 0


def test_the_digest_keeps_the_same_runs_channel_snapshot(trained, synthetic_df):
    p = Predictor.load(trained[0])
    channel = _busiest(synthetic_df)
    df = synthetic_df.copy()
    mine = df["channel_id"] == channel
    end = df.loc[mine, "fetched_at"].max()
    newest = mine & (df["channel_fetched_at"] == df.loc[mine, "channel_fetched_at"].max())
    df.loc[newest, "channel_fetched_at"] = end
    same_time = weekly_digest(p, df, channel, days=30)
    df.loc[newest, "channel_fetched_at"] = end + pd.Timedelta(seconds=3)  # fetched just after
    assert weekly_digest(p, df, channel, days=30) == same_time  # was dropped as "later"
