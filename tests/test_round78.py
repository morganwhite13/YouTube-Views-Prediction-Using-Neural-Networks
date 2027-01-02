"""Round 78: the API refuses infinite channel numbers and keeps plan titles as scored."""

import base64
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from ytviews.api import create_app  # noqa: E402


@pytest.mark.parametrize("field", ["subscribers", "channel_video_count", "channel_total_views"])
def test_infinite_channel_numbers_are_refused(trained, field):
    client = TestClient(create_app(trained[0]))
    body = f'{{"title": "x", "{field}": Infinity}}'  # JSON parsers accept this
    r = client.post("/predict", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 422, r.text


def test_a_recommended_title_that_looks_like_a_temp_name_is_kept(trained, tmp_path, monkeypatch):
    from ytviews import planner
    from ytviews.synthetic import render_thumbnail

    title = "My thumbnail-0 redesign"
    real = planner.make_plan

    def plan_that_picks_it(predictor, video, **kw):
        plan = real(predictor, video, **kw)
        plan.best = plan.best.__class__(**{**plan.best.__dict__, "title": title})
        return plan

    monkeypatch.setattr(planner, "make_plan", plan_that_picks_it)  # imported in the route
    render_thumbnail(0.5, 0.3, 1, tmp_path / "t.png")
    b64 = base64.b64encode(Path(tmp_path / "t.png").read_bytes()).decode()
    body = {"video": {"title": "Weekly Update", "subscribers": 20000, "thumbnail_base64": b64},
            "timezone": "UTC"}  # fmt: skip
    r = TestClient(create_app(trained[0])).post("/plan", json=body)
    assert r.status_code == 200, r.text
    assert f'Use the title "{title}"' in r.json()["changes"]  # was "My draft redesign"


def test_an_infinite_value_in_an_already_bounded_field_is_a_422_not_a_500(trained):
    client = TestClient(create_app(trained[0]))  # the error reply echoed Infinity back
    body = '{"title": "x", "recent_video_views": [Infinity], "age_days": NaN}'
    r = client.post("/predict", content=body, headers={"content-type": "application/json"})
    # round 142: the bad input isn't echoed back any more; the error names its field
    assert r.status_code == 422 and "recent_video_views" in r.text
