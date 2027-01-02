"""Round 169: training on tiny data. The blend weight needs enough videos (not snapshots)
and 2 inner groups; a member with fewer than 2 training rows is an error, not a saved
untrained network."""

import numpy as np
import pytest

import ytviews.pipeline as pipeline
from ytviews.features import FeatureBuilder
from ytviews.train import NeuralRegressor, TrainConfig


def _fb():
    return FeatureBuilder(text_encoder="tfidf", image_encoder="none")


def _cfg():
    return TrainConfig(ensemble=1, epochs=3, patience=2)


def test_three_channels_channel_split_uses_the_network_alone(synthetic_df):
    # the training side of a channel split: 2 channels, so the inner split trains on 1
    ids = synthetic_df["channel_id"].dropna().unique()[:2]
    two = synthetic_df[synthetic_df["channel_id"].isin(ids)].reset_index(drop=True)
    weight, scale, floor = pipeline._choose_blend_weight(
        two, "channel", _fb(), _cfg(), lambda _: None, 0.0
    )  # was: ValueError from the inner network
    assert (weight, scale, floor) == (1.0, None, None)


def test_snapshots_of_one_video_are_not_enough_to_blend(synthetic_df, monkeypatch):
    # the inner validation side: 12 snapshots of one video
    base = synthetic_df.reset_index(drop=True)
    itr = np.arange(0, len(base) - 12)
    iva = np.arange(len(base) - 12, len(base))
    base.loc[iva, "video_id"] = "one-viral-video"
    monkeypatch.setattr(pipeline, "split_frame", lambda *a, **k: (itr, iva))
    called = []
    monkeypatch.setattr(pipeline, "_fit_regressor", lambda *a, **k: called.append(1))
    out = pipeline._choose_blend_weight(base, "time", _fb(), _cfg(), lambda _: None, 0.0)
    assert out == (1.0, None, None) and not called  # was: weight and range fitted to it


def test_a_member_with_one_training_row_is_an_error():
    rng = np.random.default_rng(0)
    x = {"numeric": rng.normal(size=(3, 4)).astype(np.float32),
         "category": np.zeros(3, np.int64)}  # fmt: skip
    reg = NeuralRegressor(TrainConfig(ensemble=1, epochs=2, val_fraction=0.5),
                          n_numeric=4, embed_dims={}, n_categories=1)  # fmt: skip
    with pytest.raises(ValueError, match="training split"):
        reg.fit(x, np.array([1.0, 2.0, 3.0]), groups=np.array([0, 1, 2]))
