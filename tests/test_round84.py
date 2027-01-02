"""Round 84: the CLI reports API and file problems cleanly and keeps going where it should."""

import json
import shutil
from dataclasses import replace

import pytest
import typer
from typer.testing import CliRunner

from ytviews import cli, collect
from ytviews.cli import app
from ytviews.store import VideoStore
from ytviews.youtube import YouTubeClient

runner = CliRunner()


def _use(monkeypatch, service, budget=None):
    monkeypatch.setattr(
        cli, "_client",
        lambda quota_budget: YouTubeClient(service=service, quota_budget=budget or quota_budget),
    )  # fmt: skip


class BadKey(Exception):  # googleapiclient's HttpError carries resp.status
    resp = type("R", (), {"status": 400})()


class NoDns(Exception):  # httplib2.ServerNotFoundError is not an OSError
    pass


NoDns.__module__ = "httplib2"


def test_collect_counts_what_it_stored_before_the_quota_ran_out(fake_youtube, tmp_path,
                                                               monkeypatch):  # fmt: skip
    db = str(tmp_path / "d.db")
    _use(monkeypatch, fake_youtube, budget=4)  # the first channel fits, the second doesn't
    r = runner.invoke(app, ["collect", "--db", db, "--channel", "UC1", "--channel", "UC2"])
    assert r.exit_code == 0 and "Stopped early" in r.output, r.output
    with VideoStore(db) as store:
        stored = store.counts()["snapshots"]
    assert stored > 0 and f"Stored {stored} video snapshots" in r.output  # was "Stored 0"


@pytest.mark.parametrize("error", [BadKey("API key not valid"), NoDns("Unable to find server")])
def test_refresh_reports_an_api_failure_without_a_traceback(fake_youtube, tmp_path,
                                                           monkeypatch, error):  # fmt: skip
    _use(monkeypatch, fake_youtube)

    def fail(client, store, **kw):
        raise error

    monkeypatch.setattr(collect, "refresh", fail)
    r = runner.invoke(app, ["refresh", "--db", str(tmp_path / "d.db")])
    assert r.exit_code == 1 and "couldn't reach the YouTube API" in r.output, r.output
    assert r.exception is None or isinstance(r.exception, SystemExit)


@pytest.mark.parametrize("args", [["--videos-per-channel", "0"], ["--region", "GB"],
                                  ["--category", "20"], ["--quota-budget", "0"]])  # fmt: skip
def test_collect_refuses_options_that_would_do_nothing(tmp_path, monkeypatch, args):
    monkeypatch.setattr(cli, "_client", lambda quota_budget: pytest.fail("should not collect"))
    r = runner.invoke(app, ["collect", "--db", str(tmp_path / "d.db"), "--channel", "UC1", *args])
    assert r.exit_code == 2, r.output


def test_update_goes_on_offline_and_downloads_thumbnails_without_youtube_com(
    trained, synthetic_db, tmp_path, monkeypatch
):
    model = tmp_path / "model"
    shutil.copytree(trained[0], model)
    monkeypatch.setattr(cli, "settings", replace(cli.settings, api_key="k"))
    monkeypatch.setattr(cli, "_client", lambda quota_budget: type("C", (), {"quota_used": 0})())

    def offline(client, store, **kw):
        raise NoDns("Unable to find the server at youtube.googleapis.com")

    def blocked(store, **kw):
        raise OSError("youtube.com unreachable")

    fetched = []
    monkeypatch.setattr(collect, "refresh", offline)
    monkeypatch.setattr(collect, "detect_shorts", blocked)
    monkeypatch.setattr(collect, "download_thumbnails",
                        lambda store, folder, **kw: fetched.append(1) or (0, 0))  # fmt: skip
    r = runner.invoke(app, ["update", "--db", str(synthetic_db), "--model", str(model),
                            "--retrain", "never", "--reports", str(tmp_path / "r")])  # fmt: skip
    assert r.exit_code == 0, r.output  # was a traceback at the refresh step
    assert "skipped" in r.output and fetched  # thumbnails still tried


def test_update_without_the_youtube_extra_still_runs_the_offline_steps(
    trained, synthetic_db, tmp_path, monkeypatch
):
    model = tmp_path / "model"
    shutil.copytree(trained[0], model)
    monkeypatch.setattr(cli, "settings", replace(cli.settings, api_key="k"))

    def missing(quota_budget):
        raise typer.BadParameter("google-api-python-client is not installed")

    monkeypatch.setattr(cli, "_client", missing)
    r = runner.invoke(app, ["update", "--db", str(synthetic_db), "--model", str(model),
                            "--no-enrich", "--retrain", "never",
                            "--reports", str(tmp_path / "r")])  # fmt: skip
    assert r.exit_code == 0 and "not installed" in r.output, r.output


def test_plans_review_with_a_likes_model_is_not_a_usage_error(trained, synthetic_db, tmp_path):
    model = tmp_path / "model"
    shutil.copytree(trained[0], model)
    meta = json.loads((model / "meta.json").read_text())
    (model / "meta.json").write_text(json.dumps(meta | {"target": "likes"}))
    table = cli._review_plans(synthetic_db, model)  # raised BadParameter (exit 2 in update)
    assert table is not None


def test_doctor_and_models_report_damaged_files(trained, tmp_path):
    models = tmp_path / "models"
    shutil.copytree(trained[0], models / "good")
    shutil.copytree(trained[0], models / ".good-candidate")  # update's working folder
    (models / "broken").mkdir()
    (models / "broken" / "meta.json").write_text('{"created_at": "2026')  # cut off mid-write
    r = runner.invoke(app, ["models", str(models)])
    assert r.exit_code == 0, r.output
    assert "good" in r.output and ".good-candidate" not in r.output and "damaged" in r.output
    not_sqlite = tmp_path / "notes.db"
    not_sqlite.write_text("not a database")
    r = runner.invoke(app, ["doctor", "--db", str(not_sqlite), "--model", str(models / "broken")])
    assert r.exit_code == 1 and "can't be read" in r.output and "damaged" in r.output, r.output
    assert r.exception is None or isinstance(r.exception, SystemExit)


def test_doctor_fails_a_model_that_cannot_load(trained, tmp_path, monkeypatch):
    from ytviews import predictor

    def needs_lightgbm(path):
        raise ModuleNotFoundError("No module named 'lightgbm'", name="lightgbm")

    monkeypatch.setattr(predictor.Predictor, "load", staticmethod(needs_lightgbm))
    r = runner.invoke(
        app, ["doctor", "--db", str(tmp_path / "none.db"), "--model", str(trained[0])]
    )
    assert r.exit_code == 1 and "lightgbm" in r.output, r.output


def test_batch_with_no_rows_is_a_clear_error(trained, tmp_path):
    csv = tmp_path / "in.csv"
    csv.write_text("title\n")
    r = runner.invoke(app, ["batch", str(csv), "--model", str(trained[0]),
                            "--out", str(tmp_path / "o.csv")])  # fmt: skip
    text = " ".join(r.output.replace("│", " ").split())  # the error box wraps lines
    assert r.exit_code == 2 and "has no rows to predict" in text, r.output
