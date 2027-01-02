"""Round 76: near-constant columns and inputs without a Shorts flag stay in distribution."""

import numpy as np

from ytviews.features import FeatureBuilder, add_channel_history


def _fit(df):
    return FeatureBuilder(text_encoder="tfidf", image_encoder="none").fit(df)


def test_a_constant_non_integer_column_is_left_unscaled(synthetic_df):
    df = add_channel_history(synthetic_df.head(300)).reset_index(drop=True)
    # one channel snapshot: log1p is the same float on every row, yet pandas gives a std of
    # ~1.8e-15 for this value, not 0
    df["subscribers"] = 123_457.0
    fb = _fit(df)
    assert fb.stds_["log_subscribers"] == 1.0
    bigger = df.head(1).assign(subscribers=1_000_000.0)
    col = fb.feature_names_.index("log_subscribers")
    assert abs(fb.transform(bigger)["numeric"][0, col]) < 8  # not on the clip limit


def test_an_input_without_the_shorts_flag_reads_as_known_when_training_always_knew(synthetic_df):
    df = add_channel_history(synthetic_df.head(300)).reset_index(drop=True)
    df["is_short"] = (df["duration_s"] <= 60).astype(float)  # detected for every video
    fb = _fit(df)
    row = df.head(1).assign(is_short=np.nan)  # a prediction input: flag not given
    col = fb.feature_names_.index("short_known")
    known = df.head(1)
    assert fb.transform(row)["numeric"][0, col] == fb.transform(known)["numeric"][0, col]
