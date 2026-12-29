"""Round 68: NaN errors in the drift alarm and the promotion gate."""

import numpy as np
import pandas as pd

from ytviews.compare import Comparison, gate_candidate, paired_comparison, should_promote
from ytviews.monitor import MonitorResult
from ytviews.predictor import Predictor


def _verdict(live, ref, n=40):
    weekly = pd.DataFrame(columns=["week", "n", "mae_log"])
    return MonitorResult(pd.Timestamp("2026-01-01", tz="UTC"), n, {"mae_log": live},
                         {"mae_log": ref}, weekly).verdict  # fmt: skip


def test_a_model_whose_live_error_is_nan_is_not_called_healthy():
    assert _verdict(np.nan, 0.6).startswith("degraded")  # `update` retrains on "degraded"
    assert _verdict(0.6, np.nan).startswith("degraded")
    assert _verdict(0.6, 0.6).startswith("healthy")


def test_a_diverged_candidate_is_not_promoted_when_nothing_is_shared(
    trained, synthetic_df, tmp_path
):
    p = Predictor.load(trained[0])
    candidate = tmp_path / "c"
    candidate.mkdir()
    held = synthetic_df.head(50)  # videos the current model trained on: nothing shared
    pd.DataFrame({"video_id": held["video_id"], "fetched_at": held["fetched_at"],
                  "views": held["views"], "pred_median": np.nan}).to_csv(
        candidate / "test_predictions.csv", index=False)  # fmt: skip
    r = gate_candidate(p, candidate, synthetic_df)
    assert r.n == 0 and not should_promote(r)


def test_a_healthy_candidate_replaces_a_current_model_that_gives_nan():
    y = np.log1p(np.full(60, 1000.0))
    current = np.where(np.arange(60) % 7 == 0, np.nan, y)
    r = paired_comparison(y, current, y + 0.1, "current", "candidate")
    assert np.isfinite(r.mae_b) and not np.isfinite(r.mae_a)
    assert should_promote(r)


def test_a_finite_candidate_without_shared_videos_is_still_promoted():
    assert should_promote(Comparison("a", "b", 0, np.nan, np.nan, np.nan, np.nan))
