"""Round 98: the blended range's half-width floor applies to its outermost quantiles only."""

import numpy as np

from ytviews.blend import BlendedRegressor


class _Net:
    def __init__(self, quantiles, q):
        self.quantiles, self.q = quantiles, q

    def predict_quantiles(self, inputs, calibrated=True):
        return self.q.copy()


def _blend(quantiles, q):
    return BlendedRegressor(_Net(quantiles, q), None, None, 1.0, interval_scale=(1.0, 1.0),
                            half_width_floor=(0.1, 0.1))  # fmt: skip


def test_inner_quantiles_keep_their_own_width():
    q = np.array([[9.0, 9.95, 10.0, 10.05, 11.0]])  # p45/p55 0.05 from the median
    out = _blend((0.1, 0.45, 0.5, 0.55, 0.9), q).predict_quantiles({})
    assert np.allclose(out, q)  # was p45 9.9 and p55 10.1: floored at the outer floor


def test_a_collapsed_outer_side_is_still_floored():
    q = np.array([[9.0, 10.0, 10.0]])  # the upper side collapsed to nothing
    out = _blend((0.1, 0.5, 0.9), q).predict_quantiles({})
    assert np.allclose(out, [[9.0, 10.0, 10.1]])
