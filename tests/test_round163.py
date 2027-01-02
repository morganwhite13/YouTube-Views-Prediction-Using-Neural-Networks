"""Round 163: a backtest fold is skipped when its test window holds too few videos, not
too few rows: a few videos refreshed many times passed, and weighed in the summary as much
as a fold of hundreds."""

import pandas as pd

import ytviews.backtest as bt


def test_a_fold_of_few_often_refreshed_videos_is_skipped(synthetic_df, monkeypatch):
    first = synthetic_df.sort_values("published_at").drop_duplicates("video_id")
    keep = set(first["video_id"].head(40))
    df = synthetic_df[synthetic_df["video_id"].isin(keep)]
    # every video refreshed ten times: rows are plenty, videos are not
    df = pd.concat([df.assign(fetched_at=df["fetched_at"] + pd.Timedelta(hours=h))
                    for h in range(10)], ignore_index=True)  # fmt: skip

    class Trained(Exception):
        pass

    def no_training(*a, **k):
        raise Trained

    monkeypatch.setattr(bt, "FeatureBuilder", no_training)
    logged = []
    res = bt.backtest(df, folds=2, start=0.75, log=logged.append)  # was: trained on it
    assert res.empty and all("skipped" in m for m in logged)
