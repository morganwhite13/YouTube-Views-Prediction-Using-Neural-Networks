"""Calibration keeps predicted ranges ordered, and quantile settings are checked up front."""

import numpy as np
import pytest

from ytviews.intervals import check_quantiles, widen
from ytviews.train import TrainConfig


def test_widen_matches_the_three_quantile_rule():
    q = np.array([[1.0, 2.0, 3.0], [1.9, 2.0, 2.1]])
    out = widen(q.copy(), 1, -0.5)  # narrowing past the median stops at the median
    assert np.allclose(out, [[1.5, 2.0, 2.5], [2.0, 2.0, 2.0]])


def test_widen_never_lets_quantiles_cross_with_five_of_them():
    q = np.array([[1.0, 1.1, 2.0, 2.9, 3.0]])  # p05, p10, p50, p90, p95
    out = widen(q.copy(), 2, -0.3)  # a negative offset would push p05 above p10
    assert (np.diff(out, axis=1) >= 0).all()
    assert out[0, 2] == 2.0  # the median never moves


@pytest.mark.parametrize(
    "bad", [(0.5, 0.9), (0.1, 0.5), (0.1, 0.9), (0.9, 0.5, 0.1), (0.0, 0.5, 1.0)]
)
def test_quantile_sets_without_a_median_and_both_sides_are_refused(bad):
    with pytest.raises(ValueError, match="quantiles"):
        TrainConfig(quantiles=bad)


def test_quantile_lists_from_json_become_tuples():
    assert check_quantiles([0.1, 0.5, 0.9]) == (0.1, 0.5, 0.9)
    assert TrainConfig(quantiles=[0.05, 0.5, 0.95]).quantiles == (0.05, 0.5, 0.95)


def test_training_that_never_reaches_a_finite_loss_says_so(synthetic_df):
    from ytviews.features import FeatureBuilder, add_channel_history, log_views
    from ytviews.train import NeuralRegressor

    df = add_channel_history(synthetic_df.head(200)).reset_index(drop=True)
    fb = FeatureBuilder(text_encoder="tfidf", image_encoder="none").fit(df)
    y = log_views(df["views"].to_numpy()).astype(float)
    y[::2] = np.nan  # e.g. a corrupt target column
    reg = NeuralRegressor(TrainConfig(ensemble=1, epochs=3, patience=1), fb.n_numeric,
                          fb.embed_dims, fb.n_categories, fb.age_stats)  # fmt: skip
    with pytest.raises(ValueError, match="finite validation loss"):
        reg.fit(fb.transform(df), y, groups=df["video_id"].to_numpy())
