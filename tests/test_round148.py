"""Round 148: `ytviews synth --now` dates the synthetic data relative to a fixed time, so the
README's results table reproduces on any day (regenerated two days later, the same seed gave
different weekday and hour mixes: blend MAE 0.497 -> 0.518 on the same config)."""

import sqlite3

from typer.testing import CliRunner

from ytviews.cli import app

runner = CliRunner()
ROWS = "SELECT video_id, fetched_at, views FROM video_stats ORDER BY video_id, fetched_at"


def _synth(db, *extra):
    r = runner.invoke(app, ["synth", "--db", str(db), "--channels", "4", *extra])
    assert r.exit_code == 0, r.output
    return sqlite3.connect(db).execute(ROWS).fetchall()


def _clock_at(monkeypatch, when):
    from datetime import datetime

    import ytviews.synthetic as synthetic

    class Fixed(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.fromisoformat(when).astimezone(tz)

    monkeypatch.setattr(synthetic, "datetime", Fixed)


def test_a_fixed_now_gives_the_same_data_on_any_day(tmp_path, monkeypatch):
    _clock_at(monkeypatch, "2027-01-01T20:00:00+00:00")
    a = _synth(tmp_path / "a.db", "--now", "2026-12-30T09:45:00Z")
    plain_jan = _synth(tmp_path / "j.db")
    _clock_at(monkeypatch, "2027-03-15T08:00:00+00:00")
    b = _synth(tmp_path / "b.db", "--now", "2026-12-30T10:45:00+01:00")  # the same instant
    plain_mar = _synth(tmp_path / "m.db")
    assert a == b and a
    assert max(r[1] for r in a).startswith("2026-12-30T09:45")
    assert plain_jan != plain_mar  # without --now the data follows the clock


def test_an_unreadable_now_is_refused(tmp_path):
    import re

    r = runner.invoke(app, ["synth", "--db", str(tmp_path / "c.db"), "--now", "soon"])
    text = " ".join(re.sub(r"\x1b\[[0-9;]*m", "", r.output).split())  # CI colours and wraps it
    assert r.exit_code != 0 and "not a date and time" in text
