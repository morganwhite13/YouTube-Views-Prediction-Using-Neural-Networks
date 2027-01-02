import pandas as pd
import pytest
from typer.testing import CliRunner

from ytviews.cli import app
from ytviews.digest import subscriber_change, views_gained, weekly_digest
from ytviews.predictor import Predictor


def _busiest_channel(df: pd.DataFrame) -> str:
    return df.groupby("channel_id")["video_id"].nunique().idxmax()


def test_digest_has_every_section(trained, synthetic_df):
    p = Predictor.load(trained[0])
    channel = _busiest_channel(synthetic_df)
    text = weekly_digest(p, synthetic_df, channel, days=30)
    assert text.startswith("# ")
    for heading in ("## New uploads", "## Try next"):
        assert heading in text
    assert "Publish around" in text
    with pytest.raises(ValueError, match="no stored videos"):
        weekly_digest(p, synthetic_df, "nope")


def test_views_gained_and_subscriber_change_from_snapshots():
    t = pd.to_datetime
    df = pd.DataFrame({
        "channel_id": ["c"] * 5, "video_id": ["old", "old", "new", "stale", "stale"],
        "published_at": t(["2030-01-01", "2030-01-01", "2030-03-05", "2030-01-01", "2030-01-01"],
                          utc=True),
        "fetched_at": t(["2030-02-28", "2030-03-07", "2030-03-07", "2030-01-02", "2030-02-01"],
                        utc=True),
        "views": [1_000.0, 1_500.0, 300.0, 10.0, 20.0],
        "channel_fetched_at": t(["2030-02-28", "2030-03-07", "2030-03-07", "2030-01-02",
                                 "2030-02-01"], utc=True),
        "subscribers_at_fetch": [100.0, 130.0, 130.0, 80.0, 90.0],
    })  # fmt: skip
    start = pd.Timestamp("2030-03-01", tz="UTC")
    # the old video's 500 from 28 Feb to 7 Mar, less the day before start (6/7 of it); all 300
    # of the new one; the stale one has nothing after start
    gained, n = views_gained(df, "c", start)
    assert n == 2 and gained == pytest.approx(500 * 6 / 7 + 300)
    subs, delta = subscriber_change(df, "c", start)
    assert subs == 130.0 and delta == pytest.approx(30 * 6 / 7)
    # a period ending before the last channel snapshot doesn't count growth after it
    end = pd.Timestamp("2030-03-05", tz="UTC")
    subs, delta = subscriber_change(df, "c", pd.Timestamp("2030-02-15", tz="UTC"), end)
    assert subs == 100.0 and delta == pytest.approx(10 * 13 / 27)  # 15 Feb to 28 Feb of 1-28 Feb


def test_digest_cli_writes_markdown(trained, synthetic_db, synthetic_df, tmp_path):
    channel = _busiest_channel(synthetic_df)
    out = tmp_path / "d" / "digest.md"
    r = CliRunner().invoke(app, ["digest", "--channel-id", channel, "--db", str(synthetic_db),
                                 "-m", str(trained[0]), "--out", str(out)])  # fmt: skip
    assert r.exit_code == 0, r.output
    assert out.read_text().startswith("# ")
    r = CliRunner().invoke(app, ["digest", "--channel-id", channel, "--db", str(synthetic_db),
                                 "-m", str(trained[0]), "--timezone", "Mars/Base"])  # fmt: skip
    assert r.exit_code == 2


def test_digest_up_to_a_past_date_ignores_later_snapshots(trained, synthetic_df):
    p = Predictor.load(trained[0])
    channel = _busiest_channel(synthetic_df)
    end = synthetic_df["fetched_at"].max() - pd.Timedelta(days=30)
    bounded = synthetic_df[synthetic_df["fetched_at"] <= end]
    assert weekly_digest(p, synthetic_df, channel, end=end) == weekly_digest(
        p, bounded, channel, end=end
    )
    with pytest.raises(ValueError, match="no snapshots"):
        weekly_digest(p, synthetic_df, channel, end="2000-01-01")


def test_digest_new_uploads_ignore_older_videos_with_the_same_title(trained, synthetic_df):
    p = Predictor.load(trained[0])
    channel = _busiest_channel(synthetic_df)
    rows = synthetic_df[synthetic_df["channel_id"] == channel]
    end = rows["fetched_at"].max()
    base = rows.sort_values("fetched_at").iloc[[-1]]
    # A recurring title: this week's upload (two days old) and an earlier one with the same
    # name, last seen two days after publishing (still "young") but before the digest's week.
    new = base.assign(video_id="new", title="Weekly update", views=500.0,
                      published_at=end - pd.Timedelta(days=2), fetched_at=end)  # fmt: skip
    twin = base.assign(video_id="twin", title="Weekly update", views=400.0,
                       published_at=end - pd.Timedelta(days=7.5),
                       fetched_at=end - pd.Timedelta(days=5.5))  # fmt: skip
    df = pd.concat([synthetic_df, new, twin], ignore_index=True)
    latest = df[df["channel_id"] == channel].drop_duplicates("video_id", keep="last")
    n_new = int((latest["published_at"] >= end - pd.Timedelta(days=7)).sum())
    text = weekly_digest(p, df, channel, days=7)
    shown = [ln for ln in text.splitlines() if ln.startswith("| Weekly update |")]
    assert len(shown) == 1 and n_new >= 1


def test_a_long_digest_still_tables_uploads_older_than_30_days(trained, synthetic_df):
    p = Predictor.load(trained[0])
    channel = synthetic_df["channel_id"].value_counts().index[0]
    text = weekly_digest(p, synthetic_df, channel, days=120)
    if "Nothing published this period" not in text:
        assert "none has a snapshot yet" not in text
        assert "121-day forecast" in text


def test_period_figures_need_a_baseline_from_about_the_start():
    import numpy as np

    t = pd.to_datetime
    df = pd.DataFrame({
        "channel_id": ["c"] * 2, "video_id": ["v", "v"],
        "published_at": t(["2029-06-01"] * 2, utc=True),
        "fetched_at": t(["2029-09-01", "2030-03-07"], utc=True),  # six months apart
        "views": [1_000.0, 90_000.0],
        "channel_fetched_at": t(["2029-09-01", "2030-03-07"], utc=True),
        "subscribers_at_fetch": [100.0, 5_000.0],
    })  # fmt: skip
    start, end = pd.Timestamp("2030-03-01", tz="UTC"), pd.Timestamp("2030-03-08", tz="UTC")
    # six months of growth is not "this week's"
    assert views_gained(df, "c", start, max_baseline_age=end - start) == (0.0, 0)
    assert np.isnan(subscriber_change(df, "c", start, end)[1])


def test_no_channel_snapshot_in_the_period_means_an_unknown_change_not_zero():
    import numpy as np

    t = pd.to_datetime
    df = pd.DataFrame({
        "channel_id": ["c"] * 2, "video_id": ["v", "v"],
        "published_at": t(["2030-01-01"] * 2, utc=True),
        "fetched_at": t(["2030-02-27", "2030-03-07"], utc=True),
        "views": [1.0, 2.0],
        "channel_fetched_at": t(["2030-02-27", "2030-02-27"], utc=True),  # fetch failed this week
        "subscribers_at_fetch": [100.0, 100.0],
    })  # fmt: skip
    subs, delta = subscriber_change(df, "c", pd.Timestamp("2030-03-01", tz="UTC"),
                                    pd.Timestamp("2030-03-08", tz="UTC"))  # fmt: skip
    assert subs == 100.0 and np.isnan(delta)


def test_channel_stats_from_after_the_period_are_replaced_by_earlier_ones():
    from ytviews.digest import _channel_stats_as_of

    t = pd.to_datetime
    rows = pd.DataFrame({
        "channel_id": ["c"] * 2, "video_id": ["a", "b"],
        "fetched_at": t(["2030-02-20", "2030-03-07"], utc=True),
        "channel_fetched_at": t(["2030-02-20", "2030-03-10"], utc=True),  # after end
        "subscribers_at_fetch": [100.0, 999.0],
        "channel_views": [1e4, 9e9],
    })  # fmt: skip
    out = _channel_stats_as_of(rows, pd.Timestamp("2030-03-08", tz="UTC"))
    assert out["subscribers_at_fetch"].tolist() == [100.0, 100.0]
    assert out["channel_views"].tolist() == [1e4, 1e4]


def test_surprises_use_history_as_of_each_publish_date(trained, synthetic_df):
    from ytviews.analysis import outliers

    p = Predictor.load(trained[0])
    channel = _busiest_channel(synthetic_df)
    full = outliers(p, synthetic_df, channel, latest_only=True)
    assert full["video_id"].is_unique  # each video once
    latest = synthetic_df.sort_values("fetched_at").drop_duplicates("video_id", keep="last")
    old = outliers(p, latest, channel).set_index("video_id")["expected"]
    # with earlier uploads' later views in their history, the expectations differ
    assert (full.set_index("video_id")["expected"] - old.loc[full["video_id"]]).abs().max() > 1
