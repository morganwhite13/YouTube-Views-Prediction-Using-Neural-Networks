"""Round 147: the blend. An empty batch returns empty; non-finite inner-validation rows don't
make every range NaN or pick LightGBM alone."""

import numpy as np

from ytviews.blend import BlendedRegressor
from ytviews.features import NUMERIC_FEATURES

COL = NUMERIC_FEATURES.index("log_age_days")
Q = (0.1, 0.5, 0.9)


class _NN:
    quantiles = Q

    def predict_quantiles(self, inputs, calibrated=True):
        age = inputs["numeric"][:, COL]
        med = 10 + age  # grows with age
        return np.stack([med - 1, med, med + 1], axis=1)


class _GBM:
    def __init__(self):
        self.seen = []

    def predict(self, x):
        self.seen.append(x.copy())
        age = x[:, COL]
        return 10 + np.where(age < -2, age, -2.0)  # a split below the floor at -2


class _Features:
    def flat(self, inputs, one_hot=False):
        return inputs["numeric"]


def _inputs(ages):
    x = np.zeros((len(ages), len(NUMERIC_FEATURES)), np.float32)
    x[:, COL] = ages
    return {"numeric": x}


def test_an_empty_batch_is_empty():
    class Refuses(_GBM):
        def predict(self, x):
            assert len(x), "LightGBM: Found array with 0 sample(s)"
            return super().predict(x)

    b = BlendedRegressor(_NN(), Refuses(), _Features(), 0.5, age_floor=-2.0)
    assert b.predict_quantiles(_inputs([])).shape == (0, 3)


def test_non_finite_inner_rows_do_not_poison_the_blend(monkeypatch, synthetic_df):
    import ytviews.pipeline as pipeline
    from ytviews.features import FeatureBuilder
    from ytviews.train import NeuralRegressor, TrainConfig

    real = NeuralRegressor.predict_quantiles

    def one_nan(self, inputs, calibrated=True):
        out = real(self, inputs, calibrated)
        if len(out) > 50:  # the inner-validation rows, not a member's own checks
            out[0] = np.nan
        return out

    monkeypatch.setattr(NeuralRegressor, "predict_quantiles", one_nan)
    fb = FeatureBuilder(text_encoder="tfidf", image_encoder="none")
    cfg = TrainConfig(ensemble=1, epochs=5, patience=2)
    weight, scale, floor = pipeline._choose_blend_weight(
        synthetic_df, "time", fb, cfg, lambda _: None, 0.0
    )
    assert scale is not None and np.isfinite(scale).all()  # was (nan, nan): every range NaN
    assert np.isfinite(floor).all()
