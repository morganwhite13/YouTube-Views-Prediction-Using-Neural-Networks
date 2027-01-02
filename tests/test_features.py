import numpy as np
import pandas as pd

from ytviews.features import (
    NUMERIC_FEATURES,
    FeatureBuilder,
    add_channel_history,
    history_from_recent,
    numeric_frame,
)


def _frame(views):
    n = len(views)
    return pd.DataFrame(
        {
            "video_id": [f"v{i}" for i in range(n)],
            "channel_id": "UC1",
            "title": [f"Title {i}" for i in range(n)],
            "description": "",
            "tags": "",
            "category_id": "20",
            "published_at": pd.date_range("2024-01-01", periods=n, freq="7D", tz="UTC"),
            "fetched_at": pd.Timestamp("2024-06-01", tz="UTC"),
            "views": views,
            "subscribers": 1000.0,
            "channel_views": float(sum(views)),
            "channel_video_count": float(n),
            "duration_s": 300.0,
            "caption": 0.0,
            "definition": "hd",
        }
    )


def test_channel_history_uses_only_earlier_uploads():
    df = add_channel_history(_frame([100, 1000, 10_000, 100_000]))
    df = df.sort_values("published_at")
    assert np.isnan(df["hist_median"].iloc[0])
    assert df["hist_count"].tolist() == [0, 1, 2, 3]
    assert np.isclose(df["hist_median"].iloc[1], np.log1p(100))
    assert np.isclose(df["hist_max"].iloc[3], np.log1p(10_000))  # never sees its own views


def test_channel_average_excludes_the_video_itself_and_later_uploads():
    df = add_channel_history(_frame([100, 300])).set_index("video_id")
    # v0 was the channel's first upload: v1's 300 views came later, so no average was known
    assert np.isnan(df.loc["v0", "channel_avg_views"])
    assert df.loc["v1", "channel_avg_views"] == 100


def test_a_later_viral_upload_does_not_raise_earlier_videos_channel_average():
    df = add_channel_history(_frame([100, 200, 5_000_000])).set_index("video_id")
    assert df.loc["v1", "channel_avg_views"] == 100  # was (100 + 5M) / 2


def test_videos_without_a_channel_id_get_no_shared_history():
    raw = _frame([100, 200, 300])
    raw["channel_id"] = ""
    df = add_channel_history(raw)
    assert df["hist_median"].isna().all() and df["gap_days"].isna().all()


def test_shorts_by_length_use_the_limit_of_their_date():
    raw = _frame([100, 200])
    raw["duration_s"] = 120.0
    raw["is_short"] = np.nan
    raw.loc[0, "published_at"] = pd.Timestamp("2022-05-01", tz="UTC")
    raw.loc[1, "published_at"] = pd.Timestamp("2025-05-01", tz="UTC")
    num = numeric_frame(add_channel_history(raw))
    assert list(num["is_short"]) == [0.0, 1.0]  # 2 minutes: a Short only from October 2024


def test_history_from_recent_matches_training_definition():
    h = history_from_recent([100, 1000], [10, 20])
    assert np.isclose(h["hist_median"], np.median(np.log1p([100, 1000])))
    assert h["hist_count"] == 2
    empty = history_from_recent([])
    assert empty["hist_count"] == 0 and np.isnan(empty["hist_median"])


def test_history_at_prediction_uses_the_same_uploads_as_training():
    # ages describe the uploads whose views are given, not extra ones
    h = history_from_recent([100, 1000, 10], [5, 7, 9, 400, 500, 600])
    assert np.isclose(h["hist_log_age"], np.log1p(7))
    # a video out 30 days: uploads aged 2 and 10 days came after it and are left out
    h = history_from_recent([10, 20, 1e4, 2e4], [2, 10, 40, 60], wait_days=-30)
    assert h["hist_count"] == 2 and np.isclose(h["hist_max"], np.log1p(2e4))


def test_numeric_frame_shape_and_title_flags():
    df = add_channel_history(_frame([10, 20]))
    df.loc[0, "title"] = "$1 VS $1,000 WATER?!"
    num = numeric_frame(df)
    assert list(num.columns) == NUMERIC_FEATURES
    row = num.iloc[0]
    assert row["title_has_money"] == 1 and row["title_has_vs"] == 1
    assert row["title_has_question"] == 1 and row["title_has_exclaim"] == 1
    assert row["title_caps_ratio"] == 1.0


def test_feature_builder_is_fit_on_train_only(synthetic_df):
    df = add_channel_history(synthetic_df)
    train, test = df.iloc[:400], df.iloc[400:500].copy()
    fb = FeatureBuilder(text_encoder="tfidf", text_dim=16).fit(train)
    test.loc[:, "category_id"] = "999"  # unseen category -> index 0
    x = fb.transform(test)
    assert x["numeric"].shape == (100, len(NUMERIC_FEATURES))
    assert x["title"].shape == (100, fb.embed_dims["title"])
    assert (x["category"] == 0).all()
    assert np.isfinite(x["numeric"]).all()


def test_missing_history_is_estimated_from_subscribers(synthetic_df):
    df = add_channel_history(synthetic_df)
    fb = FeatureBuilder(text_encoder="tfidf", text_dim=8, image_encoder="none").fit(df)
    assert "hist_median" in fb.size_imputers_ and fb.size_imputers_["hist_median"][1] > 0
    row = df.head(2).copy()
    row["hist_median"] = np.nan
    row["subscribers"] = [1e3, 1e7]
    filled = fb._impute(numeric_frame(row))
    small, big = filled["hist_median"].tolist()
    assert big > small + 3  # bigger channel -> much higher estimated typical views (log scale)
