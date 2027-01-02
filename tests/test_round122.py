"""Round 122: tuning trials hold out channels for a channel split, as training does; a time
split's test set that starts earlier than when tuned (older videos collected since) warns."""

import contextlib

import pandas as pd

from ytviews import tune as tune_mod
from ytviews.train import NeuralRegressor


def test_channel_split_trials_hold_out_channels(synthetic_df, monkeypatch):
    seen = []

    def fake_fit(self, x, y, groups, **k):
        seen.append(groups)
        raise StopIteration  # enough: the groups are what's checked

    monkeypatch.setattr(NeuralRegressor, "fit", fake_fit)
    with contextlib.suppress(StopIteration):
        tune_mod.tune(synthetic_df, n_trials=1, split="channel", text_encoder="tfidf",
                      image_encoder="none", log=lambda m: None)  # fmt: skip
    assert set(seen[0]) <= set(synthetic_df["channel_id"])  # was video ids


def test_an_earlier_test_start_warns():
    tuned = {"split": "time", "test_from": "2024-06-01T00:00:00+00:00"}
    older = {"split": "time", "test_from": "2024-03-01T00:00:00+00:00"}
    newer = {"split": "time", "test_from": "2024-09-01T00:00:00+00:00"}
    assert "test_from" in (tune_mod.tuned_mismatch(tuned, older) or "")  # was None
    assert tune_mod.tuned_mismatch(tuned, newer) is None  # new uploads: fine


def test_test_from_is_the_test_sets_first_publish_time(synthetic_df):
    got = pd.Timestamp(tune_mod.test_from(synthetic_df, "time", 0.2, 0))
    assert synthetic_df["published_at"].min() < got <= synthetic_df["published_at"].max()
    assert tune_mod.test_from(synthetic_df, "random", 0.2, 0) is None
