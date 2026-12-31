"""Round 111: a plan scores every version at one moment, picks title and thumbnail together,
records the gap the video will really have, and gives strict JSON."""

import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from ytviews.planner import make_plan
from ytviews.predictor import Predictor, VideoInput
from ytviews.synthetic import render_thumbnail

DRAFT = VideoInput(title="minecraft hardcore day 12", subscribers=50_000, category_id="20",
                   duration_s=900, recent_video_views=[12_000, 8_000, 20_000],
                   recent_video_age_days=[1, 8, 15])  # undated, no as_of  # fmt: skip


@pytest.fixture(scope="module")
def predictor(trained):
    return Predictor.load(trained[0])


def test_an_undated_draft_is_planned_at_one_moment(predictor, monkeypatch):
    seen = []
    real = predictor.predict

    def predict(videos):
        videos = videos if isinstance(videos, list) else [videos]
        seen.extend(videos)
        return real(videos)

    monkeypatch.setattr(predictor, "predict", predict)
    make_plan(predictor, DRAFT)
    assert seen and None not in {v.as_of for v in seen}
    assert len({v.as_of for v in seen}) == 1  # was each version's own datetime.now()


def test_title_and_thumbnail_are_picked_as_a_pair(predictor, monkeypatch, tmp_path):
    thumbs = []
    for i, (bright, sat) in enumerate([(0.2, 0.1), (1.0, 0.9)]):
        render_thumbnail(bright, sat, i, tmp_path / f"t{i}.jpg")
        thumbs.append(str(tmp_path / f"t{i}.jpg"))
    grids = []
    real = predictor.compare_grid

    def grid(base, titles, thumbnails):
        grids.append(titles)
        out = real(base, titles, thumbnails)
        last = out.iloc[[-1]].assign(median=out["median"].max() * 10)  # the pair to pick
        return pd.concat([last, out.iloc[:-1]], ignore_index=True)

    monkeypatch.setattr(predictor, "compare_grid", grid)
    plan = make_plan(predictor, replace(DRAFT, thumbnail_path=thumbs[0]), thumbnails=thumbs[1:])
    assert grids and len(grids[0]) > 1  # several titles, each with every thumbnail
    assert plan.thumbnails is not None


def test_a_recorded_plan_has_the_gap_at_its_publish_time(predictor):
    now = datetime.now(timezone.utc)
    plan = make_plan(predictor, replace(DRAFT, as_of=now))
    late = plan.best_as_published
    assert late is not None and late.days_since_last_upload is not None
    if plan.best.published_at and plan.best.published_at > now + timedelta(hours=2):
        waited = (plan.best.published_at - now).total_seconds() / 86400
        gap = late.days_since_last_upload - plan.best.days_since_last_upload
        assert gap == pytest.approx(waited, abs=0.01)


def test_plan_json_is_strict(predictor):
    plan = make_plan(predictor, replace(DRAFT, as_of=datetime.now(timezone.utc)))
    plan.titles["vs_best"] = float("nan")  # every median 0: 0 / 0
    json.dumps(plan.to_dict(), allow_nan=False, default=str)  # was ValueError (NaN)
