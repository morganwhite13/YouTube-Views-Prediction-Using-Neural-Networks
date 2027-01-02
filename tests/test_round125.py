"""Round 125: the channel report survives NULL titles, NaN predictions and missing categories;
an empty channel id is that channel, not the whole store; twin uploads aren't history; the
report's `now` sets its publish slots and date; table dates are in the report's time zone."""

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ytviews.channel_report import _video_from_row, _video_table, channel_report_html, next_video
from ytviews.predictor import Predictor
from ytviews.report_html import _fmt_views


def test_missing_values_print_as_dashes():
    assert _fmt_views(np.nan) == "–"  # was "nan"
    rows = pd.DataFrame({"title": [np.nan], "published_at": ["2024-01-01"], "views": [5.0],
                         "expected": [np.nan], "factor": [np.nan]})  # fmt: skip
    out = _video_table(rows)  # was AttributeError on the NULL title
    assert "nan" not in out and 'class="down"' not in out


def test_no_categories_falls_back():
    latest = pd.DataFrame({
        "video_id": ["a"], "channel_id": ["c"], "title": ["t"], "category_id": [None],
        "duration_s": [600.0], "views": [10.0], "subscribers": [100.0],
        "published_at": [pd.Timestamp("2024-01-01", tz="UTC")],
        "fetched_at": [pd.Timestamp("2024-01-05", tz="UTC")],
    })  # fmt: skip
    assert next_video(latest).category_id == "24"  # was IndexError


def test_a_twin_upload_is_not_history_or_the_gap():
    t = pd.Timestamp("2024-03-05 16:00", tz="UTC")
    earlier = pd.DataFrame({
        "video_id": ["old", "short"], "views": [500.0, 50.0],
        "published_at": [t - pd.Timedelta(days=2), t - pd.Timedelta(minutes=20)],
        "fetched_at": [t + pd.Timedelta(days=1)] * 2,
    })  # fmt: skip
    row = pd.Series({"video_id": "main", "channel_id": "c", "title": "x", "category_id": "24",
                     "published_at": t, "channel_video_count": 3})  # fmt: skip
    v = _video_from_row(row, earlier)
    assert v.days_since_last_upload == 2 and v.recent_video_views == [500.0]  # was 0.014 days


def test_report_dates_now_and_empty_channel(trained, synthetic_df):
    p = Predictor.load(trained[0])
    df = synthetic_df.copy()
    ch = df["channel_id"].iloc[0]
    # an upload at 20:00 Pacific on 5 March is 04:00 UTC on 6 March
    vid = df.loc[df["channel_id"] == ch, "video_id"].iloc[0]
    df.loc[df["video_id"] == vid, "published_at"] = pd.Timestamp("2026-03-06 04:00", tz="UTC")
    now = datetime(2026, 6, 1, tzinfo=timezone.utc)
    page = channel_report_html(p, df, ch, timezone_name="America/Los_Angeles", now=now)
    assert "2026-03-05" in page and "2026-03-06" not in page  # was the UTC date
    assert "01 June 2026" in page  # was today's date
    # "" is the channel-less videos: with none, no report (was every channel's videos)
    import pytest

    with pytest.raises(ValueError):
        channel_report_html(p, df, "", now=now)
