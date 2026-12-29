"""Round 62: channel totals taken as of the channel snapshot, not the video's nearest one."""

import numpy as np
import pandas as pd

from ytviews.features import add_channel_history

T0 = pd.Timestamp("2025-01-01", tz="UTC")


def _day(d):
    return T0 + pd.Timedelta(days=d)


def _frame(rows):
    df = pd.DataFrame(rows, columns=["video_id", "published", "fetched", "views", "channel_at",
                                     "channel_views", "channel_video_count"])  # fmt: skip
    return pd.DataFrame({
        "video_id": df["video_id"], "channel_id": "c",
        "published_at": df["published"].map(_day), "fetched_at": df["fetched"].map(_day),
        "views": df["views"].astype(float),
        "channel_fetched_at": pd.Series(
            [_day(d) if pd.notna(d) else pd.NaT for d in df["channel_at"]],
            dtype="datetime64[ns, UTC]",
        ),
        "channel_views": df["channel_views"].astype(float),
        "channel_video_count": df["channel_video_count"].astype(float),
    })  # fmt: skip


def test_own_views_after_the_channel_total_are_not_left_in_the_average():
    # the video had ~20k at the day-4 channel fetch; its day-0 snapshot (1k) is nearer
    df = _frame([
        ("o", -30, 4, 30_000, 4, 60_000, 2),
        ("v", -1, 0, 1_000, 4, 60_000, 2),
        ("v", -1, 10, 50_000, 4, 60_000, 2),
    ])  # fmt: skip
    out = add_channel_history(df)
    avg = out.loc[out.video_id == "v", "channel_avg_views"]
    assert (avg < 40_000).all()  # 59k when 1k was subtracted: most of it the video's own


def test_later_uploads_count_as_they_were_at_an_old_channel_snapshot():
    df = _frame([
        ("a", -60, 9, 300_000, 9, 1_000_000, 3),
        ("v", -20, 9, 200_000, 9, 1_000_000, 3),
        ("L", 4, 9, 10_000, 9, 1_000_000, 3),
        ("L", 4, 160, 2_000_000, None, 5_000_000, 3),
    ])  # fmt: skip
    out = add_channel_history(df)
    avg = out.loc[out.video_id == "v", "channel_avg_views"].iloc[0]
    assert avg > 100_000  # 0 when L's 2M from June was subtracted from January's total


def test_rows_without_a_channel_snapshot_use_the_channels_newest_fetch():
    df = _frame([
        ("a", -400, 365, 9_000, None, 90_000, 3),
        ("v", -10, 0, 1_000, None, 90_000, 3),
        ("v", -10, 365, 40_000, None, 90_000, 3),
        ("L", 180, 365, 20_000, None, 90_000, 3),
    ])  # fmt: skip
    out = add_channel_history(df)
    counts = out.loc[out.video_id == "v", "channel_video_count"].to_numpy()
    assert np.all(counts == 2)  # the total is today's: L came after v and is in it
