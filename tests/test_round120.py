"""Round 120: uploads published together (the same time, or dates without times) aren't each
other's history or gap in training, as they aren't at prediction (SAME_UPLOAD_DAYS)."""

import pandas as pd

from ytviews.features import add_channel_history


def test_twin_uploads_are_not_each_others_history():
    t = pd.Timestamp("2024-01-01", tz="UTC")
    df = pd.DataFrame({
        "video_id": ["a", "b", "c"],
        "channel_id": ["ch"] * 3,
        "published_at": [t, t + pd.Timedelta(days=7), t + pd.Timedelta(days=7)],
        "fetched_at": [t + pd.Timedelta(days=30)] * 3,
        "views": [100, 1000, 1_000_000],
        "channel_views": [1_001_100] * 3,
        "channel_video_count": [3] * 3,
    })  # fmt: skip
    out = add_channel_history(df).set_index("video_id")
    for twin in ("b", "c"):  # was: the second of the pair had the first as history, gap 0
        assert out.loc[twin, "gap_days"] == 7
        assert out.loc[twin, "hist_count"] == 1
        assert out.loc[twin, "hist_max"] == out.loc["b", "hist_max"]
