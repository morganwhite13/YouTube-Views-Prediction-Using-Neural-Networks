"""Round 66: CLI commands fail in one clear line, refuse what they'd silently get wrong."""

import re
import shutil
import sys

import pytest
from typer.testing import CliRunner

from ytviews import cli
from ytviews.cli import app, main

runner = CliRunner()


class _Result:
    """The CLI result with plain output: in CI typer colours and wraps its error panel, which
    puts escape codes inside words like "--overwrite"."""

    def __init__(self, result):
        self.exit_code = result.exit_code
        text = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
        self.output = " ".join(re.sub(r"[│╭╮╰╯─]", " ", text).split())


def _run(*args):
    return _Result(runner.invoke(app, [str(a) for a in args], env={"COLUMNS": "200"}))


def test_no_trained_model_is_one_line(tmp_path, monkeypatch, capsys):
    argv = ["ytviews", "predict", "--model", str(tmp_path / "none"), "--title", "x"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as info:
        main()
    err = capsys.readouterr().err
    assert info.value.code == 1 and "No trained model" in err and "Traceback" not in err


def test_bad_recent_views_and_thumbnails_are_usage_errors(trained, tmp_path):
    model, _ = trained
    r = _run("predict", "--model", model, "--title", "t", "--recent-views", "1.2k,3k")
    assert r.exit_code == 2 and "comma-separated numbers" in r.output
    junk = tmp_path / "notes.jpg"
    junk.write_text("not an image", encoding="utf-8")
    r = _run("predict", "--model", model, "--title", "t", "--thumbnail", junk)
    assert r.exit_code == 2 and "not a readable image" in r.output


def test_typed_recent_views_drop_the_channels_upload_ages(monkeypatch):
    ctx = {"recent_video_views": [1.0, 2.0], "recent_video_age_days": [3.0, 9.0],
           "days_since_last_upload": 3.0, "subscribers": 10.0}  # fmt: skip
    monkeypatch.setattr(cli, "_channel_context", lambda cid: dict(ctx))
    video = cli._video_input("t", channel_id="UC1", recent_views="5000,6000,7000")
    assert video.recent_video_views == [5000.0, 6000.0, 7000.0]
    assert not video.recent_video_age_days and video.days_since_last_upload is None


def test_synth_refuses_to_replace_collected_data(tmp_path):
    from ytviews.store import VideoStore

    db = tmp_path / "youtube.db"
    with VideoStore(db) as store:
        store.upsert_channels([{"channel_id": "UCreal", "channel_title": "Real"}])
    r = _run("synth", "--db", db, "--channels", 3)
    assert r.exit_code == 2 and "--overwrite" in r.output and db.exists()
    assert _run("synth", "--db", db, "--channels", 3).exit_code == 2
    assert _run("synth", "--db", tmp_path / "s.db", "--channels", 3).exit_code == 0
    assert _run("synth", "--db", tmp_path / "s.db", "--channels", 3).exit_code == 0  # its own


def test_bad_split_target_and_dates_are_usage_errors(tmp_path):
    assert "--split must be" in _run("train", "--db", tmp_path / "x.db", "--split", "chanel").output
    assert "--target must be" in _run("train", "--db", tmp_path / "x.db", "--target", "subs").output
    r = _run("import-legacy", tmp_path / "x.json", "--db", tmp_path / "x.db",
             "--fetched-at", "03/04/2021")  # fmt: skip
    assert r.exit_code == 2 and "not an ISO date" in r.output


def test_report_and_csv_paths_are_checked(tmp_path):
    assert (
        "no trained model"
        in _run("report", "--model", tmp_path, "--html", tmp_path / "r.html").output
    )
    assert _run("batch", tmp_path / "videos.csvv").exit_code == 2


def test_a_failed_swap_puts_the_old_model_back(tmp_path, monkeypatch):
    model, cand = tmp_path / "default", tmp_path / "new"
    model.mkdir()
    (model / "meta.json").write_text("old", encoding="utf-8")
    cand.mkdir()
    real = type(cand).rename

    def rename(self, target):
        if self == cand:
            raise PermissionError("in use")
        return real(self, target)

    monkeypatch.setattr(type(cand), "rename", rename)
    with pytest.raises(PermissionError):
        cli._promote(cand, model)
    assert (model / "meta.json").read_text(encoding="utf-8") == "old"


def test_doctor_survives_a_partial_model_folder(tmp_path, trained):
    model = tmp_path / "m"
    shutil.copytree(trained[0], model)
    (model / "meta.json").write_text("{}", encoding="utf-8")
    (model / "model.pt").unlink()
    r = _run("doctor", "--model", model, "--db", tmp_path / "x.db")
    assert "KeyError" not in r.output and "has no model.pt" in r.output
