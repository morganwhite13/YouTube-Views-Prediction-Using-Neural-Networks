"""Round 152: the drift monitor and `update`'s keep-better gate."""

import json
import shutil

import pandas as pd
from typer.testing import CliRunner

import ytviews.monitor as mon
from ytviews.cli import app

runner = CliRunner()
WEEKLY = pd.DataFrame(columns=["week", "n", "mae_log"])
SINCE = pd.Timestamp("2026-01-01", tz="UTC")
REF = {"mae_log": 0.5, "n_videos": 200}


def test_one_unscorable_video_among_a_few_is_not_an_alarm():
    few = mon.MonitorResult(SINCE, 2, {"mae_log": 0.5}, REF, WEEKLY, unscored=1)
    assert not few.verdict.startswith("degraded")  # was: 1 of 3 -> degraded; retrain
    none = mon.MonitorResult(SINCE, 0, None, REF, WEEKLY, unscored=3)
    assert not none.verdict.startswith("degraded")
    many = mon.MonitorResult(SINCE, 30, {"mae_log": 0.5}, REF, WEEKLY, unscored=10)
    assert many.verdict.startswith("degraded")  # a real share still is
    broken = mon.MonitorResult(SINCE, 0, None, REF, WEEKLY, unscored=40)
    assert broken.verdict.startswith("degraded")


def _update(model, db, tmp_path, *extra):
    args = ["update", "--db", str(db), "--model", str(model), "--no-fetch", "--no-enrich"]
    return runner.invoke(app, [*args, "--reports", str(tmp_path / "r"), *extra])


def _quick(model):
    meta = json.loads((model / "meta.json").read_text())
    meta["train_config"].update(ensemble=1, epochs=8, patience=3)
    (model / "meta.json").write_text(json.dumps(meta))


def test_a_decline_counts_videos_that_could_not_be_scored(
    trained, synthetic_db, tmp_path, monkeypatch
):
    import ytviews.compare as compare

    model = tmp_path / "model"
    shutil.copytree(trained[0], model)
    _quick(model)
    # every new video unscorable: n_videos stays 0 however many arrive
    result = mon.MonitorResult(SINCE, 0, None, REF, WEEKLY, unscored=40)
    monkeypatch.setattr(mon, "monitor", lambda *a, **k: result)
    monkeypatch.setattr(compare, "should_promote", lambda c: False)
    r = _update(model, synthetic_db, tmp_path)
    assert r.exit_code == 0, r.output
    declined = json.loads((model / "meta.json").read_text())["retrain_declined"]
    assert declined["new_videos"] == 40  # was 0: "waiting for 30 more" never cleared


def test_update_restores_a_model_a_swap_stopped_half_way_retiring(
    trained, synthetic_db, tmp_path, monkeypatch
):
    model = tmp_path / "model"
    shutil.copytree(trained[0], model)
    model.rename(tmp_path / ".model-retired")  # killed between _promote's two renames
    monkeypatch.setattr(
        mon, "monitor",
        lambda *a, **k: mon.MonitorResult(SINCE, 40, {"mae_log": 0.5}, REF, WEEKLY),
    )  # fmt: skip
    r = _update(model, synthetic_db, tmp_path, "--retrain", "never")
    assert r.exit_code == 0, r.output
    assert "restored" in r.output and (model / "model.pt").exists()
    assert not (tmp_path / ".model-retired").exists()
