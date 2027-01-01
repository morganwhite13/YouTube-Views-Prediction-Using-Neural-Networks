"""Round 71: a tuned config records, and `train` checks, everything that picks its rows."""

import json

import pandas as pd
from typer.testing import CliRunner

from ytviews.cli import app


def test_tune_records_the_split_seed_target_and_snapshots(synthetic_db, tmp_path, monkeypatch):
    import ytviews.tune as tune_mod
    from ytviews.train import TrainConfig

    monkeypatch.setattr(
        tune_mod, "tune", lambda df, **kw: (TrainConfig(), pd.DataFrame({"a": [1]}))
    )
    out = tmp_path / "best.json"
    r = CliRunner().invoke(app, ["tune", "--db", str(synthetic_db), "--split", "channel",
                                 "--out", str(out)])  # fmt: skip
    assert r.exit_code == 0, r.output
    tuned = json.loads(out.read_text())["tuned_with"]
    videos = tuned.pop("videos")  # round 107: the data it was tuned on
    assert videos > 0
    assert tuned == {"split": "channel", "test_size": 0.2, "split_seed": TrainConfig().seed,
                     "target": "views", "all_snapshots": True,
                     # round 140: the input features the settings were chosen for
                     "text_encoder": "auto", "image_encoder": "auto"}  # fmt: skip


def test_train_warns_when_another_seed_draws_the_split(synthetic_db, tmp_path):
    cfg = tmp_path / "tuned.json"
    cfg.write_text(json.dumps({"epochs": 5, "patience": 2, "hidden": 16, "tuned_with": {
        "split": "channel", "test_size": 0.2, "split_seed": 42, "target": "views",
        "all_snapshots": True}}))  # fmt: skip
    r = CliRunner().invoke(app, [
        "train", "--db", str(synthetic_db), "--out", str(tmp_path / "m"), "--encoder", "tfidf",
        "--image-encoder", "none", "--config", str(cfg), "--ensemble", "1", "--no-baselines",
        "--no-refit", "--split", "channel", "--seed", "7",
    ])  # fmt: skip
    assert r.exit_code == 0, r.output
    assert "split_seed=42 (now 7)" in r.output
