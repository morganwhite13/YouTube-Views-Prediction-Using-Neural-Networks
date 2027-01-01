"""Round 136: the drift monitor and `update`'s use of it. One unscorable video no longer makes
the live error NaN (an alarm nothing cleared); a premiere fetched before training isn't
scored as unseen; a reference from too few videos leads to a retrain once there is data; a
forced retrain that is declined doesn't silence the next real alarm."""

import json
import shutil

import numpy as np
import pandas as pd
from typer.testing import CliRunner

import ytviews.monitor as mon
from ytviews.cli import app
from ytviews.predictor import Predictor

runner = CliRunner()


def _future(df, p, days=1):
    """The training data plus later uploads of the same channels (known to the model)."""
    shift = pd.Timestamp(p.meta["created_at"]) - df["published_at"].min() + pd.Timedelta(days=days)
    later = df.assign(
        published_at=df["published_at"] + shift,
        fetched_at=df["fetched_at"] + shift,
        video_id=df["video_id"] + "_new",
    )
    return pd.concat([df, later], ignore_index=True)  # fmt: skip


def test_one_unscorable_video_is_left_out(trained, synthetic_df, monkeypatch):
    p = Predictor.load(trained[0])
    df = _future(synthetic_df, p)
    real = p.predict_frame

    def one_nan(frame):
        out = np.array(real(frame), dtype=float)
        out[0] = np.nan
        return out

    monkeypatch.setattr(p, "predict_frame", one_nan)
    r = mon.monitor(p, df)
    assert r.unscored == 1 and np.isfinite(r.live["mae_log"])  # was NaN: "degraded", forever
    assert "could not be" not in r.verdict
    monkeypatch.setattr(p, "predict_frame", lambda f: np.full((len(f), 3), np.nan))
    assert mon.monitor(p, df).verdict.startswith("degraded")  # none scorable: still an alarm


def test_a_premiere_fetched_before_training_is_not_unseen(trained, synthetic_df):
    p = Predictor.load(trained[0])
    df = _future(synthetic_df, p)
    created = pd.Timestamp(p.meta["created_at"])
    vid = df.loc[df["video_id"].str.endswith("_new"), "video_id"].iloc[0]
    early = df[df["video_id"] == vid].iloc[[0]].assign(fetched_at=created - pd.Timedelta(days=1))
    before = mon.monitor(p, df).n_videos
    after = mon.monitor(p, pd.concat([df, early], ignore_index=True)).n_videos
    assert after == before - 1  # was scored as a video the model couldn't have seen


def _result(verdict_kind, n=40):
    ref = {"mae_log": 0.5, "n_videos": 12 if verdict_kind == "small" else 200}
    live = {"mae_log": 0.5}
    return mon.MonitorResult(pd.Timestamp("2026-01-01", tz="UTC"), n, live, ref,
                             pd.DataFrame(columns=["week", "n", "mae_log"]))  # fmt: skip


def _quick(model):
    meta = json.loads((model / "meta.json").read_text())
    meta["train_config"].update(ensemble=1, epochs=8, patience=3)
    (model / "meta.json").write_text(json.dumps(meta))


def _update(model, db, tmp_path, *extra):
    args = ["update", "--db", str(db), "--model", str(model), "--no-fetch", "--no-enrich"]
    return runner.invoke(app, [*args, "--reports", str(tmp_path / "r"), *extra])


def test_a_too_small_reference_is_retrained_once_there_is_data(
    trained, synthetic_db, tmp_path, monkeypatch
):
    model = tmp_path / "model"
    shutil.copytree(trained[0], model)
    _quick(model)
    monkeypatch.setattr(mon, "monitor", lambda *a, **k: _result("small"))
    r = _update(model, synthetic_db, tmp_path)
    assert r.exit_code == 0, r.output
    assert "Retraining (the training-time error is from too few videos" in r.output  # never did


def test_a_declined_forced_retrain_does_not_silence_a_later_alarm(
    trained, synthetic_db, tmp_path, monkeypatch
):
    import ytviews.compare as compare

    model = tmp_path / "model"
    shutil.copytree(trained[0], model)
    _quick(model)
    monkeypatch.setattr(mon, "monitor", lambda *a, **k: _result("healthy"))
    monkeypatch.setattr(compare, "should_promote", lambda c: False)
    r = _update(model, synthetic_db, tmp_path, "--retrain", "always")
    assert r.exit_code == 0, r.output
    assert "kept the current model" in r.output
    assert "retrain_declined" not in json.loads((model / "meta.json").read_text())  # was set
