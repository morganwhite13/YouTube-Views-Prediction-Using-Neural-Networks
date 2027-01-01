"""Round 146: NeuralRegressor.fit. Augmented copies need groups tying them to their
originals; fewer than two videos is a clear error; a constant float32 target isn't scaled by
its rounding noise; a loaded regressor keeps its age stats and doesn't share the caller's
model settings."""

import numpy as np
import pytest

from ytviews.train import NeuralRegressor, TrainConfig


def _inputs(n, rng):
    return {"numeric": rng.normal(size=(n, 3)).astype(np.float32),
            "title": rng.normal(size=(n, 4)).astype(np.float32),
            "category": np.zeros(n, dtype=np.int64)}  # fmt: skip


def _reg(**kw):
    cfg = TrainConfig(ensemble=1, epochs=3, patience=2, launch_curve=False, growth_head=False,
                      **kw)  # fmt: skip
    return NeuralRegressor(cfg, 3, {"title": 4}, 1)


def test_augmented_copies_need_groups():
    rng = np.random.default_rng(0)
    y = rng.normal(10, 1, 40).astype(np.float32)
    aug = np.r_[np.zeros(20, bool), np.ones(20, bool)]
    with pytest.raises(ValueError, match="groups"):  # was: copies validated their originals
        _reg().fit(_inputs(40, rng), y, augmented=aug)


def test_one_video_is_a_clear_error():
    rng = np.random.default_rng(0)
    y = rng.normal(10, 1, 8).astype(np.float32)
    with pytest.raises(ValueError, match="at least 2 videos"):  # was sklearn's empty train set
        _reg().fit(_inputs(8, rng), y, groups=np.zeros(8))


def test_a_constant_target_is_not_scaled_by_rounding_noise():
    rng = np.random.default_rng(0)
    y = np.full(1000, 13.1, np.float32)
    assert 0 < y.std() < 1e-5  # float32 rounding, not a real spread
    reg = _reg().fit(_inputs(1000, rng), y)
    assert reg.y_std == 1.0  # was ~1.9e-6
    assert np.allclose(reg.predict(_inputs(5, rng)), 13.1, atol=2)


def test_a_loaded_regressor_keeps_its_age_stats_and_own_settings():
    rng = np.random.default_rng(0)
    y = rng.normal(10, 1, 40).astype(np.float32)
    reg = NeuralRegressor(TrainConfig(ensemble=1, epochs=2, patience=2), 3, {"title": 4}, 1,
                          (1.5, 0.5))  # fmt: skip
    reg.fit(_inputs(40, rng), y)
    state = reg.state()
    back = NeuralRegressor.from_state(state)
    assert back.age_stats == (1.5, 0.5)  # was None: a refit dropped the launch rebuild
    back.model_kwargs["n_numeric"] = 99
    assert state["model_kwargs"]["n_numeric"] == 3  # was shared: a refit wrote into it
