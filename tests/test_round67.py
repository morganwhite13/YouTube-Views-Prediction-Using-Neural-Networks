"""Round 67: the web app and plans: readable names, paid calls gated, honest inputs."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from ytviews.planner import make_plan, plan_html, record_plan  # noqa: E402
from ytviews.predictor import Predictor, VideoInput  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def _app(trained, monkeypatch, **env):
    monkeypatch.setenv("YTVIEWS_MODEL", str(trained[0]))
    monkeypatch.delenv("YTVIEWS_ALLOW_LLM", raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return AppTest.from_file(str(APP), default_timeout=60).run()


def test_claude_toggles_are_hidden_unless_the_server_allows_them(trained, monkeypatch):
    at = _app(trained, monkeypatch)
    assert not [t for t in at.toggle if "Claude" in t.label]
    # YTVIEWS_MODEL is set: a shared server, which needs the app's own opt-in too
    at = _app(trained, monkeypatch, YTVIEWS_ALLOW_LLM="1", YTVIEWS_APP_ALLOW_LLM="1")
    assert len([t for t in at.toggle if "Claude" in t.label]) == 2


def test_zero_subscribers_is_a_new_channel_not_unknown(trained, monkeypatch):
    at = _app(trained, monkeypatch)
    at.number_input(key="subscribers").set_value(0).run()
    assert not at.exception
    video = (
        VideoInput.from_json(at.session_state["plan_for"][1])
        if "plan_for" in at.session_state
        else None
    )
    next(b for b in at.button if b.label == "Make a plan").click().run()
    video = VideoInput.from_json(at.session_state["plan_for"][1])
    assert video.subscribers == 0.0


def test_drafts_with_huge_or_infinite_numbers_load_with_defaults(trained, monkeypatch, tmp_path):
    drafts = tmp_path / "drafts.json"
    drafts.write_text('{"d": {"title": "D", "subscribers": 1e20, "minutes": Infinity}}')
    at = _app(trained, monkeypatch, YTVIEWS_DRAFTS=str(drafts), YTVIEWS_SHARED_DRAFTS="1")
    next(b for b in at.button if b.label == "Load").click().run()
    assert not at.exception
    assert at.number_input(key="subscribers").value == 100_000
    assert at.number_input(key="minutes").value == 12.0


def test_a_title_with_dollar_signs_is_shown_as_typed(trained, monkeypatch):
    import re

    from ytviews import planner

    title = "$1 vs $10,000 Minecraft Build"
    real = planner.make_plan

    def plan_that_picks_it(predictor, video, **kw):  # whichever title the model would pick
        plan = real(predictor, video, **kw)
        plan.best = plan.best.__class__(**{**plan.best.__dict__, "title": title})
        return plan

    monkeypatch.setattr(planner, "make_plan", plan_that_picks_it)
    at = _app(trained, monkeypatch)
    next(b for b in at.button if b.label == "Make a plan").click().run()
    assert not at.exception
    line = next(m.value for m in at.markdown if "Use the title" in m.value)
    assert not re.search(r"(?<!\\)\$", line)  # every $ escaped: not read as maths
    assert "10,000 Minecraft Build" in line


def test_plans_name_thumbnails_as_uploaded(trained, tmp_path):
    from ytviews.synthetic import render_thumbnail

    p = Predictor.load(trained[0])
    if not p.features.uses_thumbnails:
        pytest.skip("model without thumbnails")
    paths = []
    for i, q in enumerate((-1.0, 2.0)):
        path = tmp_path / f"ytviews_plan_{i}abc.png"
        render_thumbnail(q, 0.3, i, path)
        paths.append(str(path))
    names = {paths[0]: "holiday_a.png", paths[1]: "holiday_b.png"}
    plan = make_plan(p, VideoInput(title="Test video", subscribers=1e5), thumbnails=paths)
    assert "ytviews_plan" not in plan_html(plan, names=names)
    assert all("ytviews_plan" not in c for c in plan.changes(names=names))


def test_a_plan_for_likes_is_not_recorded(trained, tmp_path):
    from ytviews.store import VideoStore

    p = Predictor.load(trained[0])
    plan = make_plan(p, VideoInput(title="Test video", subscribers=1e5))
    plan.target = "likes"
    with VideoStore(tmp_path / "d.db") as store, pytest.raises(ValueError, match="views"):
        record_plan(store, plan)
