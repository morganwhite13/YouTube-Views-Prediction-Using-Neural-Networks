"""Round 156: the HTTP API. A naive published_at is UTC on /plan too; tags are read as the
CLI reads them; wrapped base64 is accepted; new model files that failed to load are tried
again after a while."""

import base64
import io
import shutil

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

import ytviews.api  # noqa: E402
from ytviews.api import Video, create_app  # noqa: E402

VIDEO = {"title": "I Built a Treehouse", "subscribers": 50_000, "duration_s": 600}


def test_a_naive_publish_time_is_utc_for_plan_too(trained, monkeypatch):
    import ytviews.planner as planner

    seen = {}
    real = planner.make_plan

    def spy(p, v, **k):
        seen["published_at"] = v.published_at
        return real(p, v, **k)

    monkeypatch.setattr(planner, "make_plan", spy)
    c = TestClient(create_app(trained[0]))
    video = {**VIDEO, "published_at": "2027-01-05T15:00:00"}
    r = c.post("/plan", json={"video": video, "timezone": "America/New_York"})
    assert r.status_code == 200, r.text
    assert seen["published_at"].utcoffset().total_seconds() == 0  # was naive: read in New York
    assert seen["published_at"].hour == 15


def test_tags_are_read_as_the_cli_reads_them():
    v = Video(title="t", tags=[" minecraft ", "", "a|b", "  "])
    assert v.tags == ["minecraft", "a", "b"]


def test_wrapped_base64_is_accepted(trained):
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (64, 36), (200, 30, 30)).save(buf, format="JPEG")
    wrapped = base64.encodebytes(buf.getvalue()).decode()  # 76-column lines
    assert "\n" in wrapped.strip()
    c = TestClient(create_app(trained[0]))
    r = c.post("/predict", json={**VIDEO, "thumbnail_base64": wrapped})
    assert r.status_code == 200, r.text


def test_new_model_files_that_failed_to_load_are_tried_again(trained, tmp_path, monkeypatch):
    from ytviews.predictor import Predictor

    monkeypatch.setattr(ytviews.api, "RELOAD_SETTLE_S", 0.0)
    model = tmp_path / "m"
    shutil.copytree(trained[0], model)
    client = TestClient(create_app(model))
    assert client.post("/predict", json=VIDEO).status_code == 200
    (model / "meta.json").touch()  # "retrained"
    real, calls = Predictor.load, []

    def flaky(*a, **k):  # the first load runs out of memory, as with two models loaded
        calls.append(1)
        if len(calls) == 1:
            raise MemoryError
        return real(*a, **k)

    monkeypatch.setattr(Predictor, "load", flaky)
    assert client.post("/predict", json=VIDEO).status_code == 200  # the old model answers
    assert client.post("/predict", json=VIDEO).status_code == 200
    assert len(calls) == 1  # not retried per request
    monkeypatch.setattr(ytviews.api, "RETRY_FAILED_S", 0.0, raising=False)  # time passes
    assert client.post("/predict", json=VIDEO).status_code == 200
    assert len(calls) == 2  # was never: the old model until the files changed again


# ---------------------------------------------------------------- the Streamlit app
APP = __import__("pathlib").Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def _app(monkeypatch, model, **env):
    st = pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    st.cache_resource.clear()
    st.cache_data.clear()
    monkeypatch.setenv("YTVIEWS_MODEL", str(model))
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return AppTest.from_file(str(APP), default_timeout=60)


def test_the_app_on_a_shared_server_keeps_each_visitors_drafts_apart(
    trained, monkeypatch, tmp_path
):
    shared = tmp_path / "drafts.json"
    a = _app(monkeypatch, trained[0], YTVIEWS_DRAFTS=str(shared)).run()
    a.text_input(key="title").set_value("Secret launch title").run()
    next(b for b in a.button if b.label == "Save draft").click().run()
    assert not a.exception
    b = _app(monkeypatch, trained[0], YTVIEWS_DRAFTS=str(shared)).run()  # another visitor
    assert not any(s.key == "draft_pick" for s in b.selectbox)  # was: A's draft listed
    assert not shared.exists()


def test_the_app_on_a_shared_server_needs_its_own_opt_in_for_claude(trained, monkeypatch):
    at = _app(monkeypatch, trained[0], YTVIEWS_ALLOW_LLM="1").run()
    assert not any("Claude" in t.label for t in at.toggle)  # the API's setting alone: off
    at = _app(monkeypatch, trained[0], YTVIEWS_ALLOW_LLM="1", YTVIEWS_APP_ALLOW_LLM="1").run()
    assert any("Claude" in t.label for t in at.toggle)


def test_the_app_keeps_serving_the_model_while_new_files_are_written(
    trained, monkeypatch, tmp_path
):
    model = tmp_path / "m"
    shutil.copytree(trained[0], model)
    at = _app(monkeypatch, model).run()
    assert not at.exception and not at.error
    weights = model / "model.pt"  # a save in progress: half-written just now
    weights.write_bytes(weights.read_bytes()[:100])
    at.run()
    assert not at.error  # was: "The model isn't available" / "Could not load"
    assert any("Expected views" in m.label for m in at.metric)
