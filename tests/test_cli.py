import json

from typer.testing import CliRunner

from ytviews.cli import app

runner = CliRunner()


def test_synth_and_stats(tmp_path):
    db = tmp_path / "s.db"
    result = runner.invoke(app, ["synth", "--db", str(db), "--channels", "5"])
    assert result.exit_code == 0, result.output
    result = runner.invoke(app, ["stats", "--db", str(db)])
    assert result.exit_code == 0, result.output
    assert '"channels": 5' in result.output


def test_predict_json(trained):
    model, _ = trained
    args = ["predict", "--title", "I Survived 100 Days", "--subscribers", "50000",
            "--recent-views", "1000,2000,3000", "--model", str(model), "--json"]  # fmt: skip
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    out = json.loads(result.output)
    p = out["prediction"]
    assert p["low"] <= p["median"] <= p["high"]
    assert len(out["trajectory"]) == 8


def test_compare(trained):
    model, _ = trained
    result = runner.invoke(
        app, ["compare", "Weekly Update", "I Survived 100 Days", "--model", str(model)]
    )
    assert result.exit_code == 0, result.output
    assert result.output.startswith("1.")


def test_collect_requires_a_source(tmp_path):
    result = runner.invoke(app, ["collect", "--db", str(tmp_path / "x.db")])
    assert result.exit_code != 0


def test_explain_and_suggest(trained):
    model, _ = trained
    common = ["--subscribers", "100000", "--category", "20", "--model", str(model)]
    result = runner.invoke(app, ["explain", "--title", "Weekly Update", *common])
    assert result.exit_code == 0, result.output
    assert "An average video" in result.output and "channel size" in result.output
    result = runner.invoke(app, ["suggest", "--title", "Minecraft Hardcore Ep. 12", *common])
    assert result.exit_code == 0, result.output
    assert "[rewrite]" in result.output


def test_predict_with_missing_thumbnail_errors(trained, tmp_path):
    model, _ = trained
    result = runner.invoke(
        app,
        ["predict", "--title", "x", "--thumbnail", str(tmp_path / "no.jpg"), "--model", str(model)],
    )
    assert result.exit_code != 0


def test_report_html(trained, tmp_path):
    model, _ = trained
    out = tmp_path / "report.html"
    result = runner.invoke(app, ["report", "--model", str(model), "--html", str(out)])
    assert result.exit_code == 0, result.output
    page = out.read_text()
    assert page.startswith("<!doctype html>")
    assert "<title>ytviews Model Report</title>" in page
    assert "synthetic dataset" in page  # trained on synthetic data -> flagged
    assert page.count("<circle") > 10  # scatter points rendered


def test_track_when_outliers_batch(trained, synthetic_db, tmp_path):
    model, _ = trained
    m = ["--model", str(model)]
    r = runner.invoke(app, ["track", "--title", "x", "--views", "5000", "--hours", "24", *m])
    assert r.exit_code == 0 and "Forecast:" in r.output, r.output
    r = runner.invoke(app, ["when", "--title", "x", "--timezone", "Europe/London", *m])
    assert r.exit_code == 0 and "Best times" in r.output, r.output
    r = runner.invoke(app, ["outliers", "--db", str(synthetic_db), "--top", "3", *m])
    assert r.exit_code == 0 and "Beat expectations" in r.output, r.output
    src, out = tmp_path / "in.csv", tmp_path / "out.csv"
    src.write_text("title,subscribers,category_id\nA,1000,20\nB,500000,24\n")
    r = runner.invoke(app, ["batch", str(src), "--out", str(out), *m])
    assert r.exit_code == 0, r.output
    assert "pred_median" in out.read_text()


def test_doctor_models_backtest(trained, synthetic_db, tmp_path, monkeypatch):
    model, _ = trained
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    r = runner.invoke(app, ["doctor", "--db", str(synthetic_db), "--model", str(model)])
    assert r.exit_code == 0, r.output
    assert "synthetic data!" in r.output and "repeat snapshots" in r.output
    r = runner.invoke(app, ["doctor", "--db", str(tmp_path / "none.db"), "--model", str(tmp_path)])
    assert r.exit_code == 0 and "no database" in r.output

    r = runner.invoke(app, ["models", str(model.parent)])
    assert r.exit_code == 0 and model.name in r.output, r.output

    from ytviews.backtest import backtest, summarise
    from ytviews.store import VideoStore
    from ytviews.train import TrainConfig

    with VideoStore(synthetic_db) as store:
        df = store.load_dataset(all_snapshots=True)
    cfg = TrainConfig(ensemble=1, epochs=10, patience=3)
    res = backtest(
        df, folds=2, text_encoder="tfidf", image_encoder="none", config=cfg, log=lambda _: None
    )
    assert set(res["fold"]) == {1, 2}
    assert {"neural net", "lightgbm", "channel heuristic"} <= set(res["model"])
    summary = summarise(res)
    assert summary["folds"].eq(2).all() and summary["mae_log_mean"].is_monotonic_increasing


def test_main_reports_an_outdated_model_in_one_line(trained, tmp_path, monkeypatch, capsys):
    import shutil
    import sys

    import joblib
    import pytest

    from ytviews.cli import main

    model = tmp_path / "old"
    shutil.copytree(trained[0], model)
    fb = joblib.load(model / "features.joblib")
    fb.feature_names_ = fb.feature_names_[:-1]
    joblib.dump(fb, model / "features.joblib")
    monkeypatch.setattr(sys, "argv", ["ytviews", "predict", "--model", str(model), "--title", "x"])
    with pytest.raises(SystemExit) as exit_info:
        main()
    assert exit_info.value.code == 1
    err = capsys.readouterr().err
    assert "older version of ytviews" in err and "Traceback" not in err


def test_train_cli_uses_a_tuned_config_with_flags_winning(synthetic_db, tmp_path):
    import json

    from typer.testing import CliRunner

    from ytviews.cli import app

    cfg = tmp_path / "tuned.json"
    cfg.write_text(json.dumps({"epochs": 20, "patience": 4, "hidden": 32, "ensemble": 3,
                               "tuned_with": {"split": "channel", "test_size": 0.2}}))  # fmt: skip
    out = tmp_path / "model"
    r = CliRunner().invoke(app, [
        "train", "--db", str(synthetic_db), "--out", str(out), "--encoder", "tfidf",
        "--image-encoder", "none", "--config", str(cfg), "--ensemble", "1", "--no-baselines",
        "--no-refit",
    ])  # fmt: skip
    assert r.exit_code == 0, r.output
    assert "was tuned with split=channel" in r.output  # tuned on another split: warned
    assert "Model saved to" in r.output and "MAE" in r.output
    used = json.loads((out / "meta.json").read_text())["train_config"]
    assert used["ensemble"] == 1  # the flag wins over the file
    assert used["hidden"] == 32 and used["epochs"] == 20  # the file's other values are kept


def test_train_cli_refuses_a_tiny_database(tmp_path):
    from typer.testing import CliRunner

    from ytviews.cli import app
    from ytviews.store import VideoStore

    db = tmp_path / "empty.db"
    VideoStore(db).close()
    r = CliRunner().invoke(app, ["train", "--db", str(db), "--out", str(tmp_path / "m")])
    assert r.exit_code != 0 and "collect more data first" in r.output


def test_backtest_cli_prints_folds_and_writes_csv(synthetic_db, tmp_path):
    import json

    import pandas as pd
    from typer.testing import CliRunner

    from ytviews.cli import app

    cfg = tmp_path / "small.json"
    cfg.write_text(json.dumps({"epochs": 10, "patience": 3, "ensemble": 1}))
    csv = tmp_path / "folds.csv"
    r = CliRunner().invoke(app, [
        "backtest", "--db", str(synthetic_db), "--folds", "2", "--encoder", "tfidf",
        "--image-encoder", "none", "--config", str(cfg), "--csv", str(csv),
    ])  # fmt: skip
    assert r.exit_code == 0, r.output
    assert "MAE (log) per fold:" in r.output and "Across folds:" in r.output
    folds = pd.read_csv(csv)
    assert set(folds["fold"]) == {1, 2} and "neural net" in set(folds["model"])


def test_compare_thumbnails_and_channel_report_cli(trained, synthetic_db, synthetic_df, tmp_path):
    from typer.testing import CliRunner

    from ytviews.cli import app
    from ytviews.synthetic import render_thumbnail

    model = str(trained[0])
    good, bad = tmp_path / "good.png", tmp_path / "bad.png"
    render_thumbnail(1.5, 0.3, 0, good)
    render_thumbnail(-1.5, 0.3, 0, bad)
    cli = CliRunner()
    r = cli.invoke(app, ["compare-thumbnails", str(good), str(bad), "--title", "My video",
                         "--subscribers", "50000", "--model", model])  # fmt: skip
    assert r.exit_code == 0, r.output
    lines = [ln for ln in r.output.splitlines() if ln[:2] in ("1.", "2.")]
    assert len(lines) == 2 and "100% of best" in lines[0]
    r = cli.invoke(app, ["compare-thumbnails", str(tmp_path / "nope.png"), "--title", "x",
                         "--model", model])  # fmt: skip
    assert r.exit_code != 0 and "not found" in r.output

    channel = synthetic_df["channel_id"].iloc[0]
    out = tmp_path / "report.html"
    base = ["channel-report", "--db", str(synthetic_db), "--model", model, "--out", str(out)]
    r = cli.invoke(app, [*base, "--channel-id", channel])
    assert r.exit_code == 0 and "Channel Report</title>" in out.read_text(), r.output
    r = cli.invoke(app, [*base, "--channel-id", "nope"])
    assert r.exit_code != 0
    r = cli.invoke(app, [*base, "--channel-id", channel, "--timezone", "Mars/Base"])
    assert r.exit_code != 0


def test_doctor_and_models_flag_a_model_that_needs_retraining(trained, tmp_path):
    import shutil

    import joblib

    root = tmp_path / "models"
    shutil.copytree(trained[0], root / "old")
    shutil.copytree(trained[0], root / "new")
    fb = joblib.load(root / "old" / "features.joblib")
    fb.feature_names_ = [c for c in fb.feature_names_ if not c.startswith("dow_")]  # as before
    joblib.dump(fb, root / "old" / "features.joblib")

    r = runner.invoke(app, ["models", str(root)])
    assert r.exit_code == 0, r.output
    assert "old (retrain)" in r.output and "new (retrain)" not in r.output
    r = runner.invoke(app, ["doctor", "--model", str(root / "old"), "--db", str(tmp_path / "x.db")])
    assert r.exit_code == 1 and "[FAIL] model" in r.output and "ytviews update" in r.output
    r = runner.invoke(app, ["doctor", "--model", str(root / "new"), "--db", str(tmp_path / "x.db")])
    assert "older ytviews" not in r.output


def test_report_html_escapes_model_metadata(trained, tmp_path):
    import shutil

    model = tmp_path / "m"
    shutil.copytree(trained[0], model)
    meta = json.loads((model / "meta.json").read_text())
    evil = "<img src=x onerror=alert(1)>"
    meta.update(split=evil, elapsed_s=evil)
    meta["dataset"]["published_range"] = [evil, evil]
    meta["train_config"]["ensemble"] = evil
    (model / "meta.json").write_text(json.dumps(meta))
    out = tmp_path / "report.html"
    r = runner.invoke(app, ["report", "--model", str(model), "--html", str(out)])
    assert r.exit_code == 0, r.output
    page = out.read_text()
    assert "<img src=x" not in page and "&lt;img src=x" in page


def test_track_by_title_dates_the_video_hours_ago(trained, monkeypatch):
    from datetime import datetime, timedelta, timezone

    from ytviews.predictor import Predictor

    model, _ = trained
    seen = []
    real = Predictor.track

    def spy(self, video, *a, **k):
        seen.append(video.published_at)
        return real(self, video, *a, **k)

    monkeypatch.setattr(Predictor, "track", spy)
    r = runner.invoke(app, ["track", "--title", "x", "--views", "5000", "--hours", "20",
                            "--model", str(model)])  # fmt: skip
    assert r.exit_code == 0, r.output
    expected = datetime.now(timezone.utc) - timedelta(hours=20)
    assert seen and abs((seen[0] - expected).total_seconds()) < 60  # not "published now"


def test_backtest_blends_as_the_shipped_model_does(synthetic_db, monkeypatch):
    from ytviews import backtest as bt
    from ytviews.store import VideoStore
    from ytviews.train import TrainConfig

    with VideoStore(synthetic_db) as store:
        df = store.load_dataset(all_snapshots=True)
    seen = {"weights": [], "augmented": []}
    real_gbm = bt._fit_gbm

    def gbm_spy(df, features, seed, context_dropout=0.3, augmented_weight=0.3, target="views"):
        seen["augmented"].append(augmented_weight)
        return real_gbm(df, features, seed, context_dropout, augmented_weight, target)

    def choose(*a, **k):
        seen["weights"].append(0.8)
        return 0.8, None

    monkeypatch.setattr(bt, "_fit_gbm", gbm_spy)
    monkeypatch.setattr(bt, "_choose_blend_weight", choose)
    cfg = TrainConfig(ensemble=1, epochs=10, patience=3, augmented_weight=0.6)
    res = bt.backtest(df, folds=2, text_encoder="tfidf", image_encoder="none", config=cfg,
                      log=lambda _: None)  # fmt: skip
    assert "blend" in set(res["model"]) and seen["weights"] == [0.8, 0.8]
    assert seen["augmented"] == [0.6, 0.6]  # the config's setting, as training uses
