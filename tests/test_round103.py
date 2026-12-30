"""Round 103: inputs for stored and live uploads match training's (pulse's channel totals,
channel-less rows), and the channel report's in-sample check covers every upload."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pandas as pd

from ytviews import channel_report
from ytviews.channel_report import _trained_on_channel, _video_from_row
from ytviews.predictor import Predictor


def test_pulse_passes_the_channel_totals(trained, monkeypatch):
    from conftest import FakeYouTube

    from ytviews.youtube import YouTubeClient

    class Recent(FakeYouTube):
        def video_item(self, vid):
            item = FakeYouTube.video_item(vid)
            age = timedelta(days=0.5 + 2 * int(vid[1:]))
            item["snippet"]["publishedAt"] = (datetime.now(timezone.utc) - age).strftime(
                "%Y-%m-%dT%H:%M:%SZ")  # fmt: skip
            return item

    seen = {}
    real = channel_report.live_uploads

    def spy(predictor, df, channel_id, **kw):
        seen["df"] = df
        return real(predictor, df, channel_id, **kw)

    monkeypatch.setattr(channel_report, "live_uploads", spy)
    channel_report.pulse(Predictor.load(trained[0]), YouTubeClient(service=Recent(n_uploads=20)),
                         "UC1", n=3)  # fmt: skip
    at = channel_report.channel_at_publish(seen["df"])
    assert not at.empty and at["channel_avg_views"].notna().any()  # was empty: no totals


def test_a_channel_less_video_gets_no_history_from_other_channel_less_videos(synthetic_df):
    rows = synthetic_df.sort_values("published_at").drop_duplicates("video_id").tail(12).copy()
    rows["channel_id"] = ""  # an old import with no channel ids
    row, earlier = rows.iloc[-1], rows.iloc[:-1]
    got = _video_from_row(row, earlier).to_row()
    assert got["hist_count"] == 0  # was 10: unrelated videos as its channel's history
    assert pd.isna(got["gap_days"])


def test_the_in_sample_check_covers_older_uploads():
    trained_at = pd.Timestamp("2030-03-01", tz="UTC")
    n = 80
    published = pd.date_range("2029-01-01", periods=n, freq="3D", tz="UTC")
    fetched = [pd.Timestamp("2030-02-01", tz="UTC")] * 50 + [
        pd.Timestamp("2030-05-01", tz="UTC")
    ] * 30
    latest = pd.DataFrame({"video_id": [f"v{i}" for i in range(n)], "channel_id": "UC1",
                           "published_at": published, "fetched_at": fetched})  # fmt: skip
    p = SimpleNamespace(meta={"created_at": trained_at.isoformat()})
    assert _trained_on_channel(p, latest, latest)  # was False: only the newest 30 checked
