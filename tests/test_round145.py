"""Round 145: channel features. An upload at the same time as the video (a twin) is neither
its history nor in its channel average and count, as at prediction; an upload with no
readable snapshot time doesn't crash add_channel_history; a video already out with recent
views but no ages gets no history (the list may hold the video itself); rows are grouped by
channel once."""

import numpy as np
import pandas as pd
import pytest

from ytviews.features import _later_uploads, add_channel_history, history_from_recent

T = pd.Timestamp("2024-01-01", tz="UTC")


def _frame():
    day = pd.Timedelta(days=1)
    return pd.DataFrame({
        "video_id": ["a", "b", "c"], "channel_id": "ch", "title": "x",
        "published_at": [T, T + 31 * day, T + 31 * day],  # b and c: date-only twins
        "fetched_at": T + 200 * day, "views": [100, 1_000_000, 10],
        "channel_views": 1_000_110, "channel_video_count": 3,
    })  # fmt: skip


def test_a_twins_views_are_not_in_the_channel_average():
    out = add_channel_history(_frame()).set_index("video_id")
    # c's channel at publish: a only (hist_count 1), not b's 1M views that came with it
    assert out.loc["c", "hist_count"] == 1
    assert out.loc["c", "channel_avg_views"] == pytest.approx(100)  # was 500,050
    assert out.loc["c", "channel_video_count"] == 2  # a and c itself; was 3
    assert out.loc["b", "channel_avg_views"] == pytest.approx(100)


def test_an_upload_with_no_readable_time_is_skipped():
    df = _frame()
    df.loc[0, "fetched_at"] = pd.NaT
    out = add_channel_history(df)  # was KeyError: 'a'
    assert len(out) == 3


def test_a_video_already_out_without_ages_gets_no_history():
    h = history_from_recent([5_000_000, 20_000, 30_000], None, wait_days=-3)
    assert h["hist_count"] == 0 and np.isnan(h["hist_max"])  # was its own 5M in hist_max
    # with ages the earlier uploads are kept, as before
    h = history_from_recent([5_000_000, 20_000, 30_000], [3, 10, 20], wait_days=-3)
    assert h["hist_count"] == 2
    # not out yet: the list can't hold the video itself
    assert history_from_recent([20_000, 30_000], None, wait_days=1)["hist_count"] == 2


def test_rows_are_grouped_by_channel_once(monkeypatch):
    df = _frame()
    calls = []
    real = np.flatnonzero
    monkeypatch.setattr(np, "flatnonzero", lambda *a: calls.append(1) or real(*a))
    latest = df.sort_values("published_at")
    _later_uploads(df, latest)
    assert not calls  # was a scan of every row per channel: channels x rows
