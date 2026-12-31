"""Round 109: an explanation's "average video" doesn't invent a thumbnail; dataset medians are
per video and of the model's own target."""

import copy
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ytviews.explain import _baseline_inputs
from ytviews.pipeline import dataset_summary, render_model_card


def test_the_average_video_keeps_the_videos_own_thumbnail_flag():
    p = SimpleNamespace(features=SimpleNamespace(categories_={"24": 1}, category_counts_={}))
    no_thumb = {"numeric": np.ones((1, 3), np.float32), "category": np.array([1]),
                "thumbnail": np.r_[np.zeros(4), 1.0][None].astype(np.float32)}  # fmt: skip
    base = _baseline_inputs(p, no_thumb)
    assert base["thumbnail"][0, -1] == 1  # was 0: "has a thumbnail", a made-up effect
    assert not base["thumbnail"][0, :-1].any() and not base["numeric"].any()


def _frame():
    t = pd.Timestamp("2030-01-01", tz="UTC")
    return pd.DataFrame({
        "video_id": ["a", "a", "a", "b"], "channel_id": "UC1", "category_id": "24",
        "published_at": t, "fetched_at": [t + pd.Timedelta(days=d) for d in (1, 2, 3, 1)],
        "views": [10.0, 20.0, 30.0, 1000.0], "comments": [0.0, 1.0, 2.0, 40.0],
    })  # fmt: skip


def test_medians_are_per_video_and_of_the_target():
    s = dataset_summary(_frame(), target="comments")
    assert s["median_views"] == 515.0  # newest of each video: 30 and 1000; was 25 (per row)
    assert s["median_comments"] == 21.0


def test_the_model_card_gives_the_targets_median(trained):
    meta = copy.deepcopy(trained[1])
    meta["target"] = "comments"
    meta["dataset"] |= {"median_comments": 21.0}
    card = render_model_card(meta)
    assert "Median comments per video (newest snapshot): 21" in card  # was "Median views"
