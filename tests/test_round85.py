"""Round 85: the web app survives unreadable uploads and draft-file failures, and labels plans
with the settings they were made for."""

import io
import json
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from ytviews.predictor import Predictor  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def _app(trained, monkeypatch, **env):
    monkeypatch.setenv("YTVIEWS_MODEL", str(trained[0]))
    monkeypatch.delenv("YTVIEWS_ALLOW_LLM", raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return AppTest.from_file(str(APP), default_timeout=90).run()


def _png(colour) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (64, 36), colour).save(buf, format="PNG")
    return buf.getvalue()


def test_comparing_thumbnails_with_one_unreadable_upload_compares_the_rest(trained, monkeypatch):
    if not Predictor.load(trained[0]).features.uses_thumbnails:
        pytest.skip("model without thumbnails")
    at = _app(trained, monkeypatch)
    up = at.get("file_uploader")
    cmp = next(u for u in up if u.key == "thumb_compare")
    cmp.upload("a.png", _png((200, 0, 0)), "image/png")
    cmp.upload("b.png", _png((0, 0, 200)), "image/png")
    cmp.upload("c.jpg", b"not really an image", "image/jpeg")
    at = cmp.run()
    assert not at.exception, at.exception  # was a zip(strict=True) ValueError
    assert {m.label for m in at.metric} >= {"a.png", "b.png"}


def test_a_draft_that_cannot_be_saved_is_a_message_not_a_traceback(trained, monkeypatch,
                                                                   tmp_path):  # fmt: skip
    folder = tmp_path / "drafts.json"
    folder.mkdir()  # a directory where the file should be: every write fails with an OSError
    at = _app(trained, monkeypatch, YTVIEWS_DRAFTS=str(folder), YTVIEWS_SHARED_DRAFTS="1")
    at.text_input(key="title").set_value("My video").run()
    at = next(b for b in at.button if b.label == "Save draft").click().run()
    assert not at.exception
    assert any("Couldn't save the draft" in e.value for e in at.error)


def test_loading_a_draft_that_was_deleted_keeps_the_form(trained, monkeypatch, tmp_path):
    drafts = tmp_path / "drafts.json"
    drafts.write_text(json.dumps({"d": {"title": "Saved title"}}))
    at = _app(trained, monkeypatch, YTVIEWS_DRAFTS=str(drafts), YTVIEWS_SHARED_DRAFTS="1")
    at.text_input(key="title").set_value("Typed, not saved").run()
    drafts.write_text("{}")  # deleted in another session
    at = next(b for b in at.button if b.label == "Load").click().run()
    assert not at.exception
    assert at.text_input(key="title").value == "Typed, not saved"  # was reset to the default
    assert any("Couldn't load" in e.value for e in at.error)


def test_a_stale_plan_describes_the_days_it_was_made_for(trained, monkeypatch):
    at = _app(trained, monkeypatch)
    at = next(b for b in at.button if b.label == "Make a plan").click().run()
    at = at.slider(key="days").set_value(90).run()  # the plan is now stale
    plan_text = [m.value for m in at.markdown if "end up between" in m.value]
    assert plan_text and "after 7 days" in plan_text[0], plan_text  # was "after 90 days"
