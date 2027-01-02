"""Round 159: the plan's thumbnail and publish-slot tables describe the version it
recommends. When the search keeps the draft's title, they were still ranked with the top
title, beside a "draft is already the best" headline."""

from dataclasses import replace

import pandas as pd

import ytviews.planner as planner
from ytviews.planner import make_plan
from ytviews.predictor import Predictor, VideoInput

VIDEO = VideoInput(title="I Survived 100 Days in Minecraft", subscribers=100_000, category_id="20")
BAD = "zzzz a title that predicts worse"


def test_the_slot_table_is_for_the_title_the_plan_keeps(trained, monkeypatch):
    p = Predictor.load(trained[0])
    real_predict, real_times = Predictor.predict, Predictor.publish_times
    grids = []

    def predict(self, videos, *a, **k):
        out = real_predict(self, videos, *a, **k)
        vs = videos if isinstance(videos, list) else [videos]
        return [
            replace(o, median=0.0) if v.title == BAD else o for o, v in zip(out, vs, strict=True)
        ]

    def publish_times(self, video, *a, **k):
        grids.append(video.title)
        return real_times(self, video, *a, **k)

    monkeypatch.setattr(Predictor, "predict", predict)
    monkeypatch.setattr(Predictor, "publish_times", publish_times)
    monkeypatch.setattr(planner, "suggest_titles",
                        lambda *a, **k: pd.DataFrame({"title": [BAD, VIDEO.title]}))  # fmt: skip
    plan = make_plan(p, VIDEO, timezone_name="UTC")
    assert plan.best.title == VIDEO.title  # the search kept the draft's title
    assert grids[-1] == VIDEO.title  # was: the slot table was ranked with BAD
