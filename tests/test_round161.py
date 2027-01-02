"""Round 161: digest and drafts. A video published just before the period and first
measured in it counts its views; the header's dates are the reader's; a period with no
snapshots says so; subscribers are always re-estimated up to the period's end; two
processes saving drafts to one file keep both."""

import subprocess
import sys

import pandas as pd

import ytviews.digest as digest
from ytviews.digest import views_gained, weekly_digest
from ytviews.drafts import load_drafts
from ytviews.predictor import Predictor


def _busiest(df):
    return df["channel_id"].value_counts().index[0]


def test_a_video_first_measured_in_the_period_counts_its_views():
    t = pd.to_datetime
    df = pd.DataFrame({"channel_id": ["c"], "video_id": ["v"], "views": [400.0],
                       "published_at": t(["2030-02-28 12:00"], utc=True),
                       "fetched_at": t(["2030-03-03 12:00"], utc=True)})  # fmt: skip
    gained, n = views_gained(df, "c", pd.Timestamp("2030-03-01", tz="UTC"),
                             max_baseline_age=pd.Timedelta(days=7))  # fmt: skip
    assert n == 1 and 0 < gained < 400  # was: in no period at all


def test_the_header_is_in_the_readers_time_zone_with_both_years(trained, synthetic_df):
    p = Predictor.load(trained[0])
    ch = _busiest(synthetic_df)
    end = synthetic_df.loc[synthetic_df["channel_id"] == ch, "fetched_at"].max()
    end = end.normalize() + pd.Timedelta(hours=2)  # 02:00 UTC: the evening before in LA
    df = synthetic_df[synthetic_df["fetched_at"] <= end]
    text = weekly_digest(p, df, ch, end=end, timezone_name="America/Los_Angeles")
    local_end = end.tz_convert("America/Los_Angeles")
    assert f"- {local_end:%d %b %Y}" in text.splitlines()[0]  # was: the UTC date


def test_a_period_with_no_snapshots_says_so(trained, synthetic_df):
    p = Predictor.load(trained[0])
    ch = _busiest(synthetic_df)
    last = synthetic_df.loc[synthetic_df["channel_id"] == ch, "fetched_at"].max()
    text = weekly_digest(p, synthetic_df, ch, end=last + pd.Timedelta(days=60))
    assert "No snapshots" in text and "Nothing published" not in text


def test_subscribers_are_re_estimated_up_to_the_end(trained, synthetic_df, monkeypatch):
    p = Predictor.load(trained[0])
    ch = _busiest(synthetic_df)
    calls = []
    real = digest._subscribers_as_of
    monkeypatch.setattr(digest, "_subscribers_as_of", lambda r: calls.append(1) or real(r))
    weekly_digest(p, synthetic_df, ch)  # no video row carries a later channel snapshot
    assert calls  # was: the sizes load_dataset estimated from every snapshot were kept


SAVER = """
import sys
from pathlib import Path
from ytviews.drafts import save_draft
for i in range(25):
    save_draft(f"{sys.argv[2]}-{i}", {"title": "t"}, path=Path(sys.argv[1]))
"""


def test_two_processes_saving_drafts_keep_both(tmp_path):
    path = tmp_path / "drafts.json"
    procs = [subprocess.Popen([sys.executable, "-c", SAVER, str(path), who]) for who in "ab"]
    assert all(p.wait(timeout=120) == 0 for p in procs)
    assert len(load_drafts(path)) == 50  # was: saves lost between the two processes
