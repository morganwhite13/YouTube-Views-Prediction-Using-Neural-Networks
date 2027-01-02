"""Round 73: zero-weight batches, and the blend's half-width floor at prediction time."""

import numpy as np

from ytviews.blend import BlendedRegressor
from ytviews.train import NeuralRegressor, TrainConfig


def test_augmented_weight_zero_does_not_turn_the_network_into_nan(synthetic_df):
    import torch

    from ytviews.features import FeatureBuilder, add_channel_history, log_views

    df = add_channel_history(synthetic_df.head(240)).reset_index(drop=True)
    fb = FeatureBuilder(text_encoder="tfidf", image_encoder="none").fit(df)
    y = log_views(df["views"].to_numpy())
    augmented = np.arange(len(df)) % 10 != 0  # 90%: many 8-row batches are augmented only
    cfg = TrainConfig(ensemble=1, epochs=6, patience=6, batch_size=8, augmented_weight=0.0)
    reg = NeuralRegressor(cfg, fb.n_numeric, fb.embed_dims, fb.n_categories, fb.age_stats)
    reg.fit(fb.transform(df), y, groups=df["video_id"].to_numpy(), augmented=augmented)
    weights = torch.cat([p.flatten() for p in reg.members[0].parameters()])
    assert torch.isfinite(weights).all()
    assert reg.history[0]["best_epoch"] > 1  # it kept learning instead of going NaN early


class _Net:
    quantiles = (0.1, 0.5, 0.9)

    def predict_quantiles(self, inputs, calibrated=True):
        med = inputs["numeric"][:, 0]
        q = np.stack([med - 0.5, med, med + 0.5], axis=1)
        q[0, 0] = q[0, 1]  # the network's calibration collapsed this row's lower side
        return q


def test_a_collapsed_side_still_gets_a_range_from_the_blend():
    reg = BlendedRegressor(_Net(), None, None, 1.0, interval_scale=(1.0, 1.0),
                           half_width_floor=(0.05, 0.05))  # fmt: skip
    q = reg.predict_quantiles({"numeric": np.array([[1.0], [2.0]])})
    assert q[0, 0] < q[0, 1]  # was exactly equal: a zero-width lower side
    assert np.allclose(q[1], [1.5, 2.0, 2.5])  # rows above the floor are unchanged
