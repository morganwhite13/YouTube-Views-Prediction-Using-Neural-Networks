"""Widening a predicted range without disordering it (shared by every backend; no PyTorch)."""

from __future__ import annotations

import numpy as np


def widen(q: np.ndarray, median_index: int, offset: float) -> np.ndarray:
    """Move the outermost quantiles out by ``offset`` (in by a negative one), in place.

    Columns stay ordered: no quantile crosses its inner neighbour or the median, which with more
    than three quantiles a negative offset could otherwise cause.
    """
    m = median_index
    q[:, 0] -= offset
    q[:, -1] += offset
    q[:, : m + 1] = np.minimum.accumulate(q[:, m::-1], axis=1)[:, ::-1]
    q[:, m:] = np.maximum.accumulate(q[:, m:], axis=1)
    return q


def check_quantiles(quantiles) -> tuple[float, ...]:
    """Validate a quantile set and return it sorted: distinct, inside (0, 1), with the median
    and one on each side (calibration widens the outermost two, so neither may be the median).
    Any order is accepted, as it always was (models and configs saved that way still load)."""
    raw = [float(x) for x in quantiles]
    qs = tuple(sorted(set(raw)))
    if len(qs) != len(raw) or not all(0 < x < 1 for x in qs):
        raise ValueError(f"quantiles must be distinct and inside (0, 1), got {tuple(raw)}")
    if 0.5 not in qs or qs[0] >= 0.5 or qs[-1] <= 0.5:
        raise ValueError(f"quantiles need 0.5 and at least one on each side of it, got {qs}")
    return qs
