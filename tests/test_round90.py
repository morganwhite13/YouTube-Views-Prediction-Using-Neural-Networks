"""Round 90: regressions in rounds 84-89's own changes."""

import shutil
from datetime import datetime, timezone

import pandas as pd
import pytest
from typer.testing import CliRunner

from ytviews.channel_report import channel_report_html, next_video
from ytviews.cli import app
from ytviews.predictor import Predictor
from ytviews.store import VideoStore


@pytest.fixture(scope="module")
def predictor(trained):
    return Predictor.load(trained[0])


def test_uploads_refreshed_after_the_newest_one_are_aged_at_their_own_snapshot():
    end = pd.Timestamp("2026-04-01", tz="UTC")
    pub = pd.DatetimeIndex([end - pd.Timedelta(days=d) for d in (30, 20, 6)])
    # refresh goes stalest first: the older uploads got today's snapshot, the newest one didn't
    fetched = [end, end, end - pd.Timedelta(days=5)]
    df = pd.DataFrame({"title": ["a", "b", "c"], "category_id": "20", "duration_s": 600.0,
                       "views": 5000.0, "subscribers": 1e4, "published_at": pub,
                       "fetched_at": fetched})  # fmt: skip
    video = next_video(df, now=end.to_pydatetime())
    # newest first: 1 day old at its snapshot, then 20 and 30 days (were 15 and 25)
    assert video.recent_video_age_days == pytest.approx([1.0, 20.0, 30.0])


def test_a_model_without_a_refit_only_may_have_seen_the_channel(predictor, synthetic_db):
    with VideoStore(synthetic_db) as store:
        df = store.load_dataset(all_snapshots=True)
    channel = df["channel_id"].iloc[0]
    now = datetime.now(timezone.utc).isoformat()
    split = Predictor(predictor.features, predictor.regressor,
                      dict(predictor.meta, trained_on="train split", created_at=now))  # fmt: skip
    text = channel_report_html(split, df, channel)
    assert "may have been trained on these videos" in text  # was "was trained"
    full = Predictor(predictor.features, predictor.regressor,
                     dict(predictor.meta, trained_on="all data", created_at=now))  # fmt: skip
    assert "The model was trained on these videos" in channel_report_html(full, df, channel)


def test_doctor_reports_a_database_pandas_cannot_read(trained, synthetic_db, tmp_path,
                                                     monkeypatch):  # fmt: skip
    db = tmp_path / "d.db"
    shutil.copy(synthetic_db, db)

    def corrupt(self, **kw):
        raise pd.errors.DatabaseError("Execution failed on sql: database disk image is malformed")

    monkeypatch.setattr(VideoStore, "load_dataset", corrupt)
    r = CliRunner().invoke(app, ["doctor", "--db", str(db), "--model", str(trained[0])])
    assert r.exit_code == 1 and "can't be read" in r.output, r.output  # was a traceback
