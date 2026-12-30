"""Round 99: subscribers-only inputs stay in range when training covered one channel, and a
video with no length isn't taken for a known long-form one."""

import numpy as np

from ytviews.features import FeatureBuilder, add_channel_history, numeric_frame


def _fit(df):
    return FeatureBuilder(text_encoder="tfidf", image_encoder="none").fit(df)


def test_one_channels_growth_does_not_set_the_size_relation(synthetic_df):
    df = add_channel_history(synthetic_df)
    one = df[df["channel_id"] == df["channel_id"].value_counts().index[0]].reset_index(drop=True)
    assert len(one) >= 20
    # as a real channel grows (subscribers at publish rise slowly), unlike the synthetic one
    one["subscribers"] = np.linspace(10_000, 12_000, len(one))
    assert not _fit(one).size_imputers_  # was a slope fitted to one channel's growth
    assert "hist_median" in _fit(df).size_imputers_  # across 120 channels it still is


def test_no_length_means_unknown_not_long_form(synthetic_df):
    df = add_channel_history(synthetic_df)
    fb = _fit(df)
    assert fb.short_known_rate_ >= 0.99  # Shorts flags known: a missing one counts as known
    video = df[df["duration_s"] > 600].head(1).assign(is_short=np.nan)
    row = fb._impute(numeric_frame(video.assign(duration_s=np.nan))).iloc[0]
    assert row["short_known"] == 0  # was 1, with is_short 0: "certainly not a Short"
    known = fb._impute(numeric_frame(video)).iloc[0]
    assert known["short_known"] == 1 and known["is_short"] == 0  # a 10+ minute video still is
