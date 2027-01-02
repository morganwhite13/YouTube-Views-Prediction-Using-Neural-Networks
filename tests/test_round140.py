"""Round 140: tuning. Videos without a channel id don't crash a channel split's trials; too
few videos or channels are refused before any trial runs; a diverging trial is a failed row,
not a lost search; the output folder is created; a time split whose tied cutoff moved more
videos into the test set, or other encoders, are warned about."""

import json

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

import ytviews.tune as tune_mod
from ytviews.cli import app
from ytviews.train import NeuralRegressor, TrainConfig

FAST = TrainConfig(ensemble=1, epochs=3, patience=2)


def test_videos_without_a_channel_id_do_not_crash_a_channel_split(synthetic_df):
    df = synthetic_df.copy()
    df.loc[df.index[:20], "channel_id"] = None  # old imports
    best, trials = tune_mod.tune(df, n_trials=1, split="channel", text_encoder="tfidf",
                                 image_encoder="none", base=FAST, ensemble=1,
                                 log=lambda _: None)  # fmt: skip
    assert len(trials) == 1  # was a TypeError sorting None with ids


def test_too_few_videos_or_channels_are_refused_up_front(synthetic_df):
    small = synthetic_df[synthetic_df["video_id"].isin(synthetic_df["video_id"].unique()[:20])]
    with pytest.raises(ValueError, match="videos to score configurations on"):
        tune_mod.tune(small, n_trials=1, text_encoder="tfidf", image_encoder="none",
                      base=FAST, ensemble=1, log=lambda _: None)  # fmt: skip


def test_a_diverging_trial_does_not_lose_the_search(synthetic_df, monkeypatch):
    real = NeuralRegressor.fit
    calls = []

    def sometimes(self, *a, **k):
        calls.append(1)
        if len(calls) == 2:
            raise ValueError("no finite validation loss")
        return real(self, *a, **k)

    monkeypatch.setattr(NeuralRegressor, "fit", sometimes)
    best, trials = tune_mod.tune(synthetic_df, n_trials=3, text_encoder="tfidf",
                                 image_encoder="none", base=FAST, ensemble=1,
                                 log=lambda _: None)  # fmt: skip
    assert len(trials) == 3 and np.isinf(trials["val_mae"]).sum() == 1
    assert np.isfinite(trials["val_mae"].iloc[0])


def test_tune_creates_the_output_folder(synthetic_db, tmp_path, monkeypatch):
    monkeypatch.setattr(
        tune_mod, "tune", lambda df, **kw: (TrainConfig(), pd.DataFrame({"a": [1]}))
    )
    out = tmp_path / "runs" / "best.json"
    r = CliRunner().invoke(app, ["tune", "--db", str(synthetic_db), "--out", str(out)])
    assert r.exit_code == 0, r.output  # was FileNotFoundError after the whole search
    tuned = json.loads(out.read_text())["tuned_with"]
    assert tuned["text_encoder"] == "auto" and "test_tied" in tuned


def test_more_tied_videos_in_the_test_set_are_a_mismatch():
    then = {"test_from": "2026-05-01T00:00:00+00:00", "test_tied": 15}
    same = {"test_from": "2026-05-01T00:00:00+00:00", "test_tied": 15}
    more = {"test_from": "2026-05-01T00:00:00+00:00", "test_tied": 30}
    assert tune_mod.tuned_mismatch(then, same) is None
    assert "test_tied" in tune_mod.tuned_mismatch(then, more)  # was None: same cutoff time
    fewer = {"test_from": "2026-05-01T00:00:00+00:00", "test_tied": 5}
    assert tune_mod.tuned_mismatch(then, fewer) is None  # tied videos moved out of the test set
    later = {"test_from": "2026-06-01T00:00:00+00:00", "test_tied": 40}
    assert tune_mod.tuned_mismatch(then, later) is None  # a later cutoff: all newer than tuning's
    assert "text_encoder" in tune_mod.tuned_mismatch({"text_encoder": "tfidf"},
                                                     {"text_encoder": "auto"})  # fmt: skip
