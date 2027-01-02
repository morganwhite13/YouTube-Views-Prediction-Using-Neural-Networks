"""Round 119: below the age floor the blend never adds views for a younger video; a channel
split's network members hold out whole channels."""

from types import SimpleNamespace

import numpy as np

from ytviews import pipeline
from ytviews.blend import BlendedRegressor
from ytviews.features import NUMERIC_FEATURES


def test_younger_than_the_floor_never_gains_views():
    col = NUMERIC_FEATURES.index("log_age_days")

    class Net:  # no growth head: the median falls as age rises
        def predict_quantiles(self, inputs):
            m = 5.0 - inputs["numeric"][:, col]
            return np.stack([m - 1, m, m + 1], axis=1)

    me = SimpleNamespace(age_floor=1.0, nn=Net(), quantiles=[0.1, 0.5, 0.9])
    x = np.zeros((2, len(NUMERIC_FEATURES)), np.float32)
    x[:, col] = [0.2, 2.0]  # one row below the floor, one above
    nn_median = Net().predict_quantiles({"numeric": x})[:, 1]
    out = BlendedRegressor._below_floor_growth(me, {"numeric": x}, nn_median)
    assert (out <= 0).all()  # was +0.8: the younger video got more views


def test_a_channel_split_holds_out_channels(trained, synthetic_df, monkeypatch):
    from ytviews.predictor import Predictor
    from ytviews.train import NeuralRegressor, TrainConfig

    seen = {}
    monkeypatch.setattr(
        NeuralRegressor, "fit", lambda self, x, y, groups, **k: seen.update(g=groups)
    )
    features = Predictor.load(trained[0]).features
    df = synthetic_df.head(50)
    pipeline._fit_regressor(df, features, TrainConfig(), None, 0.0, split="channel")
    assert set(seen["g"]) <= set(df["channel_id"])  # was video ids
