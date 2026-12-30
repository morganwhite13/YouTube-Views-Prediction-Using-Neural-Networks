"""Round 102: the digest and `track --video-id` score stored uploads with the channel figures
training gives them (count and average views at publish), not an unknown average."""

import numpy as np
import pandas as pd
import pytest

from ytviews.channel_report import _video_from_row, channel_at_publish
from ytviews.features import add_channel_history


def test_stored_uploads_get_trainings_channel_figures(synthetic_db):
    from ytviews.store import VideoStore

    df = VideoStore(synthetic_db).load_dataset(all_snapshots=True)
    trained = add_channel_history(df).sort_values("fetched_at").drop_duplicates(
        "video_id", keep="last").set_index("video_id")  # fmt: skip
    channel = df[df["channel_id"] == df["channel_id"].iloc[0]]
    at_publish = channel_at_publish(channel)
    latest = channel.sort_values("fetched_at").drop_duplicates("video_id", keep="last")
    checked = 0
    for _, row in latest.iterrows():
        want = trained.loc[row["video_id"]]
        if pd.isna(want["channel_avg_views"]):
            continue
        earlier = channel[channel["published_at"] < row["published_at"]]
        got = _video_from_row(row, earlier, at_publish).to_row()
        assert got["channel_avg_views"] == pytest.approx(want["channel_avg_views"])  # was NaN
        assert got["channel_video_count"] == want["channel_video_count"]
        checked += 1
    assert checked >= 3


def test_rows_without_channel_totals_fall_back_to_the_row(synthetic_df):
    assert channel_at_publish(pd.DataFrame(columns=["channel_id"])).empty
    row = synthetic_df.sort_values("fetched_at").iloc[-1]
    got = _video_from_row(row, synthetic_df.iloc[:0], at_publish=None).to_row()
    assert got["channel_video_count"] == row["channel_video_count"]
    assert np.isnan(got["channel_avg_views"])  # no figures from training: unknown, as before
