"""Round 107: a tuned config records the data it was tuned on; `train` and `update` warn when
a channel or random split would now draw a different partition."""

import json
import shutil

from typer.testing import CliRunner

from ytviews.cli import app
from ytviews.tune import tuned_mismatch

runner = CliRunner()
CHANNEL = {"split": "channel", "test_size": 0.2, "split_seed": 0, "target": "views",
           "all_snapshots": True, "videos": 100}  # fmt: skip


def test_more_videos_matter_for_a_channel_split_not_a_time_split():
    assert tuned_mismatch(CHANNEL, CHANNEL | {"videos": 120}) == "videos=100 (now 120)"
    timed = CHANNEL | {"split": "time"}
    assert tuned_mismatch(timed, timed | {"videos": 120, "split_seed": 5}) is None


def test_train_warns_on_new_data_and_keeps_the_record(synthetic_db, tmp_path):
    cfg = tmp_path / "tuned.json"
    cfg.write_text(json.dumps({"epochs": 5, "patience": 2, "hidden": 16,
                               "tuned_with": CHANNEL | {"videos": 3}}))  # fmt: skip
    out = tmp_path / "m"
    r = runner.invoke(app, [
        "train", "--db", str(synthetic_db), "--out", str(out), "--encoder", "tfidf",
        "--image-encoder", "none", "--config", str(cfg), "--ensemble", "1", "--no-baselines",
        "--no-refit", "--split", "channel", "--seed", "0",
    ])  # fmt: skip
    assert r.exit_code == 0, r.output
    assert "videos=3 (now" in r.output  # was silent: same split, size and seed
    assert json.loads((out / "meta.json").read_text())["tuned_with"]["videos"] == 3  # was lost


def test_update_warns_when_its_retrain_reshuffles_a_tuned_split(trained, synthetic_db, tmp_path):
    model = tmp_path / "model"
    shutil.copytree(trained[0], model)
    meta = json.loads((model / "meta.json").read_text())
    meta["train_config"].update(ensemble=1, epochs=8, patience=3)
    meta |= {"split": "channel", "tuned_with": CHANNEL | {"videos": 3}}
    (model / "meta.json").write_text(json.dumps(meta))
    r = runner.invoke(app, ["update", "--db", str(synthetic_db), "--model", str(model),
                            "--no-fetch", "--no-enrich", "--retrain", "always",
                            "--reports", str(tmp_path / "rep")])  # fmt: skip
    assert r.exit_code == 0, r.output
    assert "videos=3 (now" in r.output and "retrain may test on rows" in r.output  # was silent
