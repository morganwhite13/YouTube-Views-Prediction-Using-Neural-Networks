"""Round 151: the channel report."""

from datetime import datetime, timezone

import pandas as pd

import ytviews.channel_report as cr
from ytviews.channel_report import channel_report_html, live_uploads
from ytviews.predictor import Predictor


def _busiest(df):
    return df.groupby("channel_id")["video_id"].nunique().idxmax()


def _section(page, heading):
    return page.split(f"<h2>{heading}</h2>", 1)[1].split("</section>", 1)[0]


def test_wins_and_misses_hold_only_their_own_kind(trained, synthetic_df, monkeypatch):
    p = Predictor.load(trained[0])
    real = cr.outliers

    def all_short(*a, **k):  # every upload fell short: 0.9x down to 0.3x
        t = real(*a, **k)
        factor = pd.Series([0.9 - 0.6 * i / max(len(t) - 1, 1) for i in range(len(t))])
        return t.assign(factor=factor, verdict="below expectations")

    monkeypatch.setattr(cr, "outliers", all_short)
    page = channel_report_html(p, synthetic_df, _busiest(synthetic_df))
    assert "<tr>" not in _section(page, "Biggest wins")
    assert "No upload beat" in _section(page, "Biggest wins")
    assert "<tr>" in _section(page, "Biggest misses")


def test_a_naive_now_is_utc_for_the_publish_slots_too(trained, synthetic_df, monkeypatch):
    p = Predictor.load(trained[0])
    seen = []
    real = Predictor.publish_times

    def spy(self, video, tz, *a, start=None, **k):
        seen.append(start)
        return real(self, video, tz, *a, start=start, **k)

    monkeypatch.setattr(Predictor, "publish_times", spy)
    channel_report_html(p, synthetic_df, _busiest(synthetic_df),
                        timezone_name="America/Los_Angeles",
                        now=datetime(2026, 12, 30, 12))  # fmt: skip
    # read in LA it would be 20:00 UTC
    assert seen[0] == datetime(2026, 12, 30, 12, tzinfo=timezone.utc)


def test_uploads_not_out_yet_at_now_are_not_still_growing(trained, synthetic_df):
    p = Predictor.load(trained[0])
    first = synthetic_df.sort_values("fetched_at").drop_duplicates("video_id", keep="last")
    age = (first["fetched_at"] - first["published_at"]).dt.total_seconds() / 86400
    young = first[(age > 0.2) & (age < 5)].sort_values("published_at")
    newest = young.iloc[-1]  # an upload hours old at its snapshot
    now = (newest["published_at"] - pd.Timedelta(hours=1)).to_pydatetime()  # before it aired
    out = live_uploads(p, synthetic_df, newest["channel_id"], max_age_days=30, now=now)
    assert newest["video_id"] not in set(out["video_id"])
