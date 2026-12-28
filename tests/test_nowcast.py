import numpy as np
import pandas as pd
import pytest

from ytviews.nowcast import FALLBACK, snapshot_pairs
from ytviews.predictor import Predictor, VideoInput

VIDEO = VideoInput(title="I Survived 100 Days in Minecraft", subscribers=100_000, category_id="20")


def test_snapshot_pairs_pick_earliest_and_latest():
    t = pd.Timestamp("2024-01-01", tz="UTC")
    df = pd.DataFrame(
        {
            "video_id": ["a", "a", "a", "b"],
            "published_at": [t] * 4,
            "fetched_at": [t + pd.Timedelta(days=d) for d in (2, 5, 30, 10)],
            "views": [10, 20, 30, 5],
        }
    )
    early, late = snapshot_pairs(df)
    assert early["video_id"].tolist() == ["a"]  # b has a single snapshot
    assert early["views"].tolist() == [10] and late["views"].tolist() == [30]


def test_model_ships_a_calibrated_nowcast(trained):
    _, meta = trained
    nc = meta["nowcast"]
    assert nc["calibrated"] and nc["n_pairs"] >= 20
    assert nc["form"] == "ramp"
    assert 0.3 < nc["b"] + nc["c"] * np.log1p(1.0) < 1.5  # a day-old surprise largely persists
    assert nc["resid_q"][0] < 0 < nc["resid_q"][1]


def test_track_forecast(trained):
    model, _ = trained
    from datetime import datetime, timedelta, timezone

    p = Predictor.load(model)
    # the video as track scores it: published a day ago, not a planned upload published now
    live = VideoInput(
        **{**VIDEO.__dict__, "published_at": datetime.now(timezone.utc) - timedelta(days=1)}
    )
    expected_now = p.predict(VideoInput(**{**live.__dict__, "age_days": 1.0}))[0].median
    ahead = p.track(live, observed_views=expected_now * 4, observed_age_days=1.0)
    behind = p.track(live, observed_views=expected_now / 4, observed_age_days=1.0)
    assert np.isclose(ahead.vs_expected, 4, rtol=0.05)
    f = ahead.forecast
    assert f["days"].min() > 1 and (f["low"] >= ahead.observed_views).all()
    assert (np.diff(f["median"]) >= 0).all() and (f["low"] <= f["median"]).all()
    assert ahead.forecast["median"].iloc[-1] > behind.forecast["median"].iloc[-1]


def test_track_without_calibration_falls_back(trained):
    model, _ = trained
    p = Predictor.load(model)
    p.meta["nowcast"] = dict(FALLBACK)
    nc = p.track(VIDEO, observed_views=1000, observed_age_days=2)
    assert not nc.calibrated and len(nc.forecast) > 0


def test_early_views_beat_the_model_alone_on_held_out_pairs(synthetic_df, trained):
    import zlib

    from ytviews.features import add_channel_history, log_views
    from ytviews.nowcast import fit_nowcast, snapshot_pairs

    p = Predictor.load(trained[0])
    df = add_channel_history(synthetic_df).reset_index(drop=True)
    half = df["video_id"].map(lambda v: zlib.crc32(v.encode()) % 2)
    nc = fit_nowcast(p.features, p.regressor, df[half == 0])
    early, late = snapshot_pairs(df[half == 1])  # pairs the calibration never saw
    assert len(early) >= 20
    pe = p.regressor.predict(p.features.transform(early))
    pl = p.regressor.predict(p.features.transform(late))
    yl = log_views(late["views"].to_numpy())
    e1 = log_views(early["views"].to_numpy()) - pe
    ages = (early["fetched_at"] - early["published_at"]).dt.total_seconds().to_numpy() / 86400
    late_ages = (late["fetched_at"] - late["published_at"]).dt.total_seconds().to_numpy() / 86400
    from ytviews.nowcast import surprise_ahead

    nowcast = pl + surprise_ahead(nc, e1, ages, np.log(late_ages / ages))
    assert np.abs(nowcast - yl).mean() < 0.6 * np.abs(pl - yl).mean()


def test_forecast_range_widens_with_the_horizon(trained):
    model, meta = trained
    nc = meta["nowcast"]
    assert nc["spread"][0] > 0 and nc["spread"][1] >= 0
    assert nc["resid_qz"][0] < 0 < nc["resid_qz"][1]
    p = Predictor.load(model)
    p.meta["nowcast"] = dict(nc, spread=[0.05, 0.1], resid_qz=[-1.0, 1.0])  # a clear growth
    f = p.track(VIDEO, observed_views=5_000, observed_age_days=1.0, days=(2, 30, 365)).forecast
    width = np.log1p(f["high"]) - np.log1p(f["low"])
    assert width.is_monotonic_increasing and width.iloc[-1] > 2 * width.iloc[0]
    # models saved before the scaled range keep their one fixed width
    p.meta["nowcast"] = {k: v for k, v in nc.items() if k not in ("spread", "resid_qz")}
    assert len(p.track(VIDEO, observed_views=5_000, observed_age_days=1.0).forecast) > 0


def test_recentre_uses_the_mean_like_the_fit(monkeypatch):
    from ytviews import nowcast as nc_mod

    class Reg:
        def predict(self, x):
            return np.zeros(len(x))

    class Features:
        def transform(self, df):
            return df

    t = pd.Timestamp
    early = pd.DataFrame({"views": [np.expm1(1.0)] * 30, "published_at": t("2024-01-01", tz="UTC"),
                          "fetched_at": t("2024-01-03", tz="UTC")})  # fmt: skip
    skew = np.r_[np.zeros(27), [5.0, 5.0, 5.0]]  # mostly no surprise, a few big ones
    late = early.assign(views=np.expm1(1.0 + skew), fetched_at=t("2024-02-01", tz="UTC"))
    monkeypatch.setattr(nc_mod, "snapshot_pairs", lambda df: (early, late))
    out = nc_mod.recentre({"calibrated": True, "b": 1.0, "c": 0.0}, Features(), Reg(), None)
    assert np.isclose(out["a"], skew.mean())  # the median (0) would shift the stored range


def test_a_stored_video_counts_earlier_uploads_as_they_were_when_it_went_up():
    from ytviews.channel_report import _video_from_row

    t = pd.Timestamp
    row = pd.Series({"title": "new", "category_id": "20", "published_at": t("2024-03-01", tz="UTC"),
                     "views": 10.0})  # fmt: skip
    utc = [t(d, tz="UTC") for d in ("2024-02-25", "2024-09-01", "2024-09-01")]
    earlier = pd.DataFrame({
        "video_id": ["a", "a", "b"],
        "published_at": [t("2024-02-01", tz="UTC")] * 2 + [t("2024-02-20", tz="UTC")],
        "fetched_at": utc,
        "views": [1_000.0, 50_000.0, 7_000.0],
    })  # fmt: skip
    v = _video_from_row(row, earlier)
    # a: its snapshot from before the video (1,000), not six months later; b: only a later one
    assert v.recent_video_views == [7_000.0, 1_000.0]
    assert v.to_row()["hist_count"] == 2  # an old database no longer drops them


def test_a_live_video_is_not_part_of_its_own_history():
    from datetime import datetime, timedelta, timezone

    now = datetime.now(timezone.utc)
    # "published 20 hours ago" (rounded); the channel's list includes the video itself, really
    # 20.5 hours old, and two earlier uploads
    v = VideoInput(title="t", published_at=now - timedelta(hours=20), channel_video_count=10,
                   recent_video_views=[5000.0, 100.0, 300.0],
                   recent_video_age_days=[20.5 / 24, 5.0, 9.0])  # fmt: skip
    row = v.to_row()
    assert row["hist_count"] == 2  # not its own 5,000 views
    assert abs(row["gap_days"] - (5.0 - 20 / 24)) < 1e-6  # the upload before it, not itself
    assert row["channel_video_count"] == 10.0  # already out: no +1 for a planned upload


def test_a_forecast_just_ahead_stays_next_to_the_observed_views(trained):
    p = Predictor.load(trained[0])
    expected = p.predict(VideoInput(**{**VIDEO.__dict__, "age_days": 0.9}))[0].median
    for factor in (0.1, 10):  # far behind and far ahead of the model
        f = p.track(VIDEO, expected * factor, 0.9, days=(1.0, 30.0)).forecast
        model_1d = p.predict(VideoInput(**{**VIDEO.__dict__, "age_days": 1.0}))[0].median
        # 2.4 hours later: about where the video is now, not pulled most of the way back
        assert 0.7 < (f["median"].iloc[0] / model_1d) / factor < 1.4


def test_track_of_a_live_video_without_a_publish_time(trained):
    from datetime import datetime, timedelta, timezone

    p = Predictor.load(trained[0])
    # a channel with 3 uploads, the newest 3 days old (before this video, which is 2 days old)
    live = {**VIDEO.__dict__, "channel_video_count": 3, "recent_video_views": [1e4, 2e4, 5e4],
            "recent_video_age_days": [3.0, 10.0, 20.0]}  # fmt: skip
    published = datetime.now(timezone.utc) - timedelta(days=2)
    given = p.track(VideoInput(**{**live, "published_at": published}), 5000, 2.0)
    unknown = p.track(VideoInput(**{**live, "published_at": None}), 5000, 2.0)
    # the same video: not scored as a planned upload published "now"
    assert np.isclose(given.expected_views, unknown.expected_views, rtol=1e-3)


def test_forecast_ramps_from_the_observed_surprise_to_the_fit():
    from ytviews.nowcast import MIN_RATIO, surprise_ahead

    nc = {"form": "ramp", "a": 0.1, "b": 0.5, "c": 0.0}
    assert surprise_ahead(nc, 1.0, 2.0, 0.0) == pytest.approx(1.0)  # nothing to fade yet
    assert surprise_ahead(nc, 1.0, 2.0, np.log(MIN_RATIO)) == pytest.approx(0.6)
    assert surprise_ahead(nc, 1.0, 2.0, 3.0) == pytest.approx(0.6)
    old = {"a": 0.1, "b": 0.5, "c": 0.0}  # saved without a form: the fit at every horizon
    assert surprise_ahead(old, 1.0, 2.0, 0.0) == pytest.approx(0.6)
    decay = {"form": "decay", "a": 0.0, "b": -0.1, "c": 0.0}
    assert surprise_ahead(decay, 1.0, 2.0, 2.0) == pytest.approx(0.8)
