"""Round 104: model comparisons resample channels, not videos; models without a training time
don't crash the monitor or `update`."""

import json
import shutil

import numpy as np
import pytest
from typer.testing import CliRunner

from ytviews.cli import app
from ytviews.compare import paired_comparison
from ytviews.monitor import monitor
from ytviews.predictor import Predictor

runner = CliRunner()


def test_one_channels_errors_count_once_not_per_video():
    # two channels: A is much better on the big one, B on the small one. Per video the
    # interval is tight (many videos agree); per channel there are only two independent units
    y = np.zeros(80)
    a = np.r_[np.full(50, 0.1), np.full(30, 1.0)]
    b = np.r_[np.full(50, 1.0), np.full(30, 0.1)]
    groups = np.array(["big"] * 50 + ["small"] * 30)
    assert paired_comparison(y, a, b).verdict == "A is better"  # per video, as before
    by_channel = paired_comparison(y, a, b, groups=groups)
    # two channels are too few to resample (round 121): no verdict either way
    assert by_channel.verdict.startswith("too few channels")
    assert by_channel.n == 80 and by_channel.mae_a == pytest.approx(
        paired_comparison(y, a, b).mae_a
    )


def test_a_model_without_a_training_time_still_monitors_with_since(trained, synthetic_df):
    p = Predictor.load(trained[0])
    p.meta.pop("created_at")
    r = monitor(p, synthetic_df, since="2026-05-01")  # was KeyError
    assert r.n_videos > 0 and r.in_sample  # unknown training time: may have trained on them
    with pytest.raises(ValueError, match="give since"):
        monitor(p, synthetic_df)


def test_update_retrains_a_model_without_a_training_time(trained, synthetic_db, tmp_path):
    model = tmp_path / "model"
    shutil.copytree(trained[0], model)
    meta = json.loads((model / "meta.json").read_text())
    meta.pop("created_at")
    meta["train_config"].update(ensemble=1, epochs=8, patience=3)
    (model / "meta.json").write_text(json.dumps(meta))
    args = ["update", "--db", str(synthetic_db), "--model", str(model), "--no-fetch",
            "--no-enrich", "--reports", str(tmp_path / "rep")]  # fmt: skip
    r = runner.invoke(app, args)
    assert r.exit_code == 0, r.output  # was a KeyError in the monitor
    assert "no training time" in r.output
    assert json.loads((model / "meta.json").read_text()).get("created_at")
