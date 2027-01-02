"""Round 105: backtest folds split by videos, not snapshot rows, and report a once-per-video
error beside the all-snapshot one."""

import numpy as np
import pandas as pd

from ytviews import backtest as bt


def _frame():
    # 100 videos a day apart; the older half refreshed 9 times, the newer half once
    rows = []
    t0 = pd.Timestamp("2030-01-01", tz="UTC")
    for i in range(100):
        pub = t0 + pd.Timedelta(days=i)
        for s in range(9 if i < 50 else 1):
            fetched = pub + pd.Timedelta(days=1 + 10 * s)
            rows.append({"video_id": f"v{i:03d}", "published_at": pub, "fetched_at": fetched,
                         "views": 100.0})  # fmt: skip
    return pd.DataFrame(rows)


def test_folds_hold_the_promised_share_of_videos():
    df = _frame()
    edges, before = bt.fold_edges(df, folds=2, start=0.5)
    shares = [df.loc[m, "video_id"].nunique() / 100 for m in before]
    assert shares == [0.5, 0.75, 1.0]  # was 0.5 -> 0.9 of the rows' worth: first 50 of rows
    # each test fold: the next 25 videos, whatever their snapshot counts
    assert [df.loc[before[k + 1] & ~before[k], "video_id"].nunique() for k in range(2)] == [25, 25]


def test_summary_reports_the_once_per_video_error():
    res = pd.DataFrame({"fold": [1, 2], "model": "net", "mae_log": [0.5, 0.6],
                        "within_2x": 0.7, "median_factor_error": 1.6,
                        "mae_log_newest": [0.4, 0.45]})  # fmt: skip
    s = bt.summarise(res)
    assert np.isclose(s.loc["net", "mae_log_newest_mean"], 0.425)
