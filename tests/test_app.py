from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def test_app_renders_prediction(trained, monkeypatch):
    model, _ = trained
    monkeypatch.setenv("YTVIEWS_MODEL", str(model))
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    assert any("Expected views" in m.label for m in at.metric)


def test_app_plan_tab(trained, monkeypatch):
    model, _ = trained
    monkeypatch.setenv("YTVIEWS_MODEL", str(model))
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    next(b for b in at.button if b.label == "Make a plan").click().run()
    assert not at.exception
    labels = {m.label for m in at.metric}
    assert {"Your draft", "Best found", "Uplift"} <= labels


def test_app_explains_the_range_and_saves_and_loads_drafts(trained, monkeypatch, tmp_path):
    model, _ = trained
    monkeypatch.setenv("YTVIEWS_MODEL", str(model))
    monkeypatch.setenv("YTVIEWS_DRAFTS", str(tmp_path / "drafts.json"))
    monkeypatch.setenv("YTVIEWS_SHARED_DRAFTS", "1")  # one user: the drafts file itself
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert any("in 10) end up between" in m.value for m in at.markdown)
    at.text_input(key="title").set_value("My saved title").run()
    next(b for b in at.button if b.label == "Save draft").click().run()
    assert not at.exception
    at.text_input(key="title").set_value("Something else").run()
    next(b for b in at.button if b.label == "Load").click().run()
    assert not at.exception
    assert at.text_input(key="title").value == "My saved title"


def test_app_plan_flow_shows_every_step(trained, monkeypatch, tmp_path):
    model, _ = trained
    monkeypatch.setenv("YTVIEWS_MODEL", str(model))
    monkeypatch.setenv("YTVIEWS_DRAFTS", str(tmp_path / "drafts.json"))
    monkeypatch.setenv("YTVIEWS_SHARED_DRAFTS", "1")  # one user: the drafts file itself
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    next(b for b in at.button if b.label == "Make a plan").click().run()
    steps = [m.value for m in at.markdown if m.value.startswith("#### ")]
    assert steps == ["#### 1. The result", "#### 2. What to change", "#### 3. What to expect",
                     "#### 4. Keep it"]  # fmt: skip
    next(b for b in at.button if b.label == "Save the best version as a draft").click().run()
    assert not at.exception
    from ytviews.drafts import load_drafts

    assert any(name.endswith("(plan)") for name in load_drafts(tmp_path / "drafts.json"))


def test_app_explains_a_model_from_an_older_feature_set(trained, monkeypatch, tmp_path):
    import shutil

    import joblib

    model = tmp_path / "old"
    shutil.copytree(trained[0], model)
    fb = joblib.load(model / "features.joblib")
    fb.feature_names_ = fb.feature_names_[:-1]
    joblib.dump(fb, model / "features.joblib")
    monkeypatch.setenv("YTVIEWS_MODEL", str(model))
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    assert any("older ytviews" in e.value for e in at.error)


def test_view_counts_with_thousands_separators_are_one_number_each():
    from ytviews.drafts import parse_view_counts

    assert parse_view_counts("12,345\n48,900\n7,210") == ([12345.0, 48900.0, 7210.0], [])
    assert parse_view_counts("10,20,30") == ([10.0, 20.0, 30.0], [])  # a plain list
    # a comma then a space separates the list, so "100,200," is one number written with a
    # separator, as in "12,345, 6,789"
    assert parse_view_counts("100,200, 300") == ([100200.0, 300.0], [])
    assert parse_view_counts("1,234,567 nan -5 inf abc") == (
        [1234567.0],
        ["nan", "-5", "inf", "abc"],
    )


def test_a_draft_out_of_bounds_or_missing_fields_loads_safely(trained, monkeypatch, tmp_path):
    import json

    model, _ = trained
    monkeypatch.setenv("YTVIEWS_MODEL", str(model))
    drafts = tmp_path / "drafts.json"
    monkeypatch.setenv("YTVIEWS_SHARED_DRAFTS", "1")
    drafts.write_text(json.dumps({"old": {"title": "Old", "days": 0, "minutes": -1}}))
    monkeypatch.setenv("YTVIEWS_DRAFTS", str(drafts))
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    at.number_input(key="video_count").set_value(500).run()
    next(b for b in at.button if b.label == "Load").click().run()
    assert not at.exception
    assert at.slider(key="days").value == 7 and at.number_input(key="minutes").value == 12.0
    assert at.number_input(key="video_count").value == 0  # not carried over from the old form


def test_compare_titles_survive_a_title_edit(trained, monkeypatch):
    model, _ = trained
    monkeypatch.setenv("YTVIEWS_MODEL", str(model))
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    at.text_area(key="candidates").set_value("A\nB\nC").run()
    at.text_input(key="title").set_value("A new draft title").run()
    assert not at.exception and at.text_area(key="candidates").value == "A\nB\nC"


def test_a_plan_from_another_timezone_is_flagged_stale(trained, monkeypatch):
    model, _ = trained
    monkeypatch.setenv("YTVIEWS_MODEL", str(model))
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    next(b for b in at.button if b.label == "Make a plan").click().run()
    zones = at.selectbox(key="plan_zone").options
    at.selectbox(key="plan_zone").select(zones[0]).run()
    assert not at.exception
    assert any("since this plan was made" in i.value for i in at.info)


def test_a_model_that_fails_to_load_shows_an_error(trained, monkeypatch, tmp_path):
    import shutil

    model = shutil.copytree(trained[0], tmp_path / "model")
    weights = model / "model.pt"  # half-written, as while `ytviews update` rewrites it
    weights.write_bytes(weights.read_bytes()[:100])
    monkeypatch.setenv("YTVIEWS_MODEL", str(model))
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    # a shared server (YTVIEWS_MODEL fixed): nothing about its paths or libraries
    assert not at.exception and any("isn't available" in e.value for e in at.error)
    assert not any(str(model) in e.value for e in at.error)
