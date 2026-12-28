"""Channel-level summaries use the channel's size today, not its size at the last upload."""

import pandas as pd

from ytviews.channel_report import current_subscribers, next_video


def _channel(subs_at_publish, subs_at_fetch, fetched):
    n = len(subs_at_publish)
    return pd.DataFrame({
        "video_id": [f"v{i}" for i in range(n)], "channel_id": "UC1", "title": "t",
        "category_id": "20", "duration_s": 600.0, "views": 1000.0,
        "published_at": pd.date_range("2024-01-01", periods=n, freq="30D", tz="UTC"),
        "fetched_at": pd.to_datetime(fetched, utc=True),
        "subscribers": subs_at_publish, "subscribers_at_fetch": subs_at_fetch,
    })  # fmt: skip


def test_current_subscribers_is_the_count_at_the_latest_fetch():
    # last upload months ago at ~100K (the estimate at publish); 200K when last fetched
    df = _channel([90e3, 100e3], [150e3, 200e3], ["2024-05-01", "2024-09-01"])
    assert current_subscribers(df) == 200e3
    assert next_video(df).subscribers == 200e3
    # without the fetch column (older callers), fall back to the per-video column
    assert current_subscribers(df.drop(columns="subscribers_at_fetch")) == 100e3


def test_heatmap_keeps_24_columns_on_a_daylight_saving_day(trained):
    from datetime import datetime, timezone

    from ytviews.channel_report import _heatmap
    from ytviews.predictor import Predictor, VideoInput

    p = Predictor.load(trained[0])
    # the week holding the UK spring-forward (30 March 2025: 01:00-02:00 doesn't exist)
    grid = p.publish_times(VideoInput(title="t", subscribers=5e4), "Europe/London",
                           start=datetime(2025, 3, 26, tzinfo=timezone.utc))  # fmt: skip
    assert grid.groupby("weekday_index").size().min() < 24  # the short day is there
    html = _heatmap(grid)
    # 25 header cells, then per weekday a label and exactly 24 hour cells
    assert html.count("<div") - 2 == 25 + 7 * 25


def test_channel_report_scores_with_history_as_of_publish(trained, synthetic_df, monkeypatch):
    from ytviews.analysis import outliers
    from ytviews.channel_report import channel_report_html
    from ytviews.predictor import Predictor

    p = Predictor.load(trained[0])
    channel = synthetic_df.groupby("channel_id")["video_id"].nunique().idxmax()
    seen = {}
    import ytviews.channel_report as cr

    real = cr.outliers

    def spy(pred, df, ch, **k):
        seen.update(k)
        return real(pred, df, ch, **k)

    monkeypatch.setattr(cr, "outliers", spy)
    channel_report_html(p, synthetic_df, channel)
    assert seen.get("latest_only") is True
    assert outliers(p, synthetic_df, channel, latest_only=True)["video_id"].is_unique
