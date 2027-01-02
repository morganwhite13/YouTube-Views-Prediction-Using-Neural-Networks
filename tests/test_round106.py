"""Round 106: metrics with a constant target, and on scipy before 1.10."""

from collections import namedtuple

import numpy as np
import pytest

from ytviews import evaluate
from ytviews.evaluate import regression_metrics


def test_r2_is_undefined_for_a_constant_target():
    m = regression_metrics(np.zeros(3), np.array([1.0, 2.0, 3.0]))
    assert np.isnan(m["r2_log"])  # was -13.0 (1 - the sum of squared errors)
    assert m["mae_log"] == pytest.approx(2.0)


def test_spearman_works_with_scipy_before_1_10(monkeypatch):
    old_result = namedtuple("SpearmanrResult", ["correlation", "pvalue"])  # no .statistic
    monkeypatch.setattr(evaluate, "spearmanr", lambda a, b: old_result(0.5, 0.1))
    m = regression_metrics(np.arange(5.0), np.arange(5.0) ** 2)
    assert m["spearman"] == 0.5  # was AttributeError, after a whole training run
