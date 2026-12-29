"""Round 83: backtest folds split publish-time ties; one failed benchmark split keeps the rest."""

import pandas as pd
import pytest

from ytviews import backtest as bt
from ytviews import benchmark


def test_videos_published_on_the_same_day_are_split_at_a_fold_edge(synthetic_df, monkeypatch):
    base = synthetic_df.drop_duplicates("video_id").head(100).reset_index(drop=True)
    days = [0] * 40 + [1] * 40 + [2] * 20  # date-only imports: whole days tie
    df = base.assign(published_at=pd.Timestamp("2024-01-01", tz="UTC")
                     + pd.to_timedelta(days, unit="D"))  # fmt: skip
    lines = []

    class Stop(Exception):
        pass

    def stop(*a, **kw):
        raise Stop

    monkeypatch.setattr(bt, "FeatureBuilder", stop)  # the fold sizes are all this checks
    with pytest.raises(Stop):
        bt.backtest(df, folds=2, start=0.5, log=lines.append)
    assert not any("skipped" in ln for ln in lines)  # was: the whole tied day went to training
    assert "(50 rows)" in lines[0] and "(25 rows)" in lines[0], lines


def test_a_split_that_cannot_be_trained_is_skipped_not_fatal(trained, synthetic_df, tmp_path,
                                                            monkeypatch):  # fmt: skip
    meta = trained[1]

    def experiment(df, out, *, split, **kw):
        if split == "channel":
            raise ValueError("The 'channel' split left no test rows")
        return meta

    monkeypatch.setattr(benchmark, "run_experiment", experiment)
    path = benchmark.run_benchmark(synthetic_df, tmp_path, log=lambda _: None)
    text = path.read_text()
    assert "The channel split was skipped" in text  # was: a traceback and no file at all
