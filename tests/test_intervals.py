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
    "bad", [(0.5, 0.9), (0.1, 0.5), (0.1, 0.9), (0.1, 0.5, 0.5, 0.9), (0.0, 0.5, 1.0)]
)
def test_quantile_sets_without_a_median_and_both_sides_are_refused(bad):
    with pytest.raises(ValueError, match="quantiles"):
        TrainConfig(quantiles=bad)


def test_quantiles_in_any_order_still_load_sorted():
    # configs and models saved with another order worked before the checks were added
    assert TrainConfig(quantiles=(0.9, 0.5, 0.1)).quantiles == (0.1, 0.5, 0.9)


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


def test_gap_since_the_last_upload_for_a_video_already_out():
    from datetime import datetime, timedelta, timezone

    from ytviews.predictor import VideoInput

    five_days_ago = datetime.now(timezone.utc) - timedelta(days=5)
    v = VideoInput(title="t", published_at=five_days_ago,
                   recent_video_views=[1e4, 2e4], recent_video_age_days=[12.0, 20.0])  # fmt: skip
    assert abs(v._gap_days(five_days_ago) - 7.0) < 0.01  # uploaded 12 days ago, this one 5
    newer = VideoInput(title="t", recent_video_views=[1e4], recent_video_age_days=[2.0])
    assert np.isnan(newer._gap_days(five_days_ago))  # that upload came after this video


def test_history_ages_are_floored_as_in_training():
    from ytviews.features import MIN_AGE_DAYS, history_from_recent

    h = history_from_recent([1e4], [0.05])  # uploaded just over an hour ago
    assert h["hist_log_age"] == pytest.approx(np.log1p(max(0.05, MIN_AGE_DAYS)))


def test_the_gap_uses_the_newest_upload_from_before_the_video():
    from datetime import datetime, timedelta, timezone

    from ytviews.predictor import VideoInput

    now = datetime.now(timezone.utc)
    ten_days_ago = now - timedelta(days=10)
    v = VideoInput(title="t", recent_video_age_days=[3.0, 12.0, 20.0])  # no views needed
    assert abs(v._gap_days(ten_days_ago, now) - 2.0) < 1e-9  # 12 days ago, not the 3-day one
    assert np.isnan(v._gap_days(now - timedelta(days=30), now))  # every upload came after it


def test_a_video_planned_now_right_after_an_upload_treats_it_as_a_twin():
    from ytviews.predictor import VideoInput

    # as in training: an upload within the hour before a video is its twin, neither its
    # history nor the last upload (training's gaps are never under an hour)
    row = VideoInput(title="t", recent_video_views=[1000.0], recent_video_age_days=[0.0]).to_row()
    assert np.isnan(row["gap_days"]) and row["hist_count"] == 0.0


def test_a_planned_video_counts_itself_in_the_channel_count_as_in_training():
    from datetime import datetime, timedelta, timezone

    from ytviews.predictor import VideoInput

    planned = VideoInput(title="t", channel_video_count=1, channel_total_views=5000).to_row()
    assert planned["channel_video_count"] == 2.0  # its own upload included
    assert planned["channel_avg_views"] == 5000.0  # the average is still of the existing one
    past = datetime.now(timezone.utc) - timedelta(days=3)
    live = VideoInput(title="t", published_at=past, channel_video_count=2).to_row()
    assert live["channel_video_count"] == 2.0  # already out: the count includes it


def test_blend_calibration_ignores_rows_whose_range_collapsed():
    from ytviews.pipeline import _calibrate_blend

    rng = np.random.default_rng(0)
    n = 200
    y = rng.normal(0, 1, n)
    blended = y + rng.normal(0, 0.5, n)
    q = np.column_stack([blended - 1.0, blended, blended + 1.0])
    q[:60, 0] = q[:60, 1]  # 30% of rows: the lower side collapsed to the median
    s_lo, s_hi = _calibrate_blend(q, blended, y, (0.1, 0.5, 0.9))
    assert s_lo < 10 and s_hi < 10  # was ~1e5: every range stretched by the collapsed rows


def test_too_few_rows_for_an_inner_split_uses_the_network_alone(synthetic_df, monkeypatch):
    from ytviews import pipeline

    def nothing_after_the_cutoff(df, *a, **k):
        return np.arange(len(df)), np.array([], dtype=int)

    monkeypatch.setattr(pipeline, "split_frame", nothing_after_the_cutoff)
    logs = []
    out = pipeline._choose_blend_weight(synthetic_df, "time", None, TrainConfig(), logs.append,
                                        0.3)  # fmt: skip
    assert out == (1.0, None, None) and "network alone" in logs[0]
