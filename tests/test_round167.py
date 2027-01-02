"""Round 167: explanations. Tags alone give the description text; uploads' ages alone give
the channel history; caption and HD keep their effect without a duration; the history a
model imputes from subscribers counts under channel size."""

from dataclasses import replace

import numpy as np

import ytviews.explain as ex
from ytviews.explain import explain, not_given
from ytviews.predictor import Predictor, VideoInput

BARE = VideoInput(title="Weekly Update", subscribers=100_000, category_id="20")


def test_tags_alone_give_the_description_text():
    assert "description text" not in not_given(replace(BARE, tags=["minecraft", "survival"]))


def test_upload_ages_alone_give_the_channel_history():
    assert "channel history" not in not_given(replace(BARE, recent_video_age_days=[2.0]))


def test_caption_and_hd_keep_their_effect_without_a_duration(trained):
    p = Predictor.load(trained[0])
    effects = explain(p, replace(BARE, caption=True, hd=False)).effects.set_index("group")
    assert effects.loc["format", "given"]  # was: "not given", its effect in the baseline


def test_history_imputed_from_subscribers_counts_under_channel_size(trained, monkeypatch):
    p = Predictor.load(trained[0])
    seen = {}
    real = ex.shapley_values

    def spy(value, n):
        seen["baseline"] = value[0]
        return real(value, n)

    monkeypatch.setattr(ex, "shapley_values", spy)
    explain(p, BARE)
    small = seen["baseline"]
    explain(p, replace(BARE, subscribers=1_000))
    # the "average inputs" baseline no longer depends on this channel's size
    assert np.isclose(small, seen["baseline"])
