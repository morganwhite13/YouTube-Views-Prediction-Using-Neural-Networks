import base64
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from ytviews.channel_report import channel_report_html, live_uploads
from ytviews.cli import app
from ytviews.images import attach_thumbnails, thumbnail_dir_for
from ytviews.planner import make_plan, plan_html
from ytviews.predictor import Predictor, VideoInput
from ytviews.store import VideoStore
from ytviews.synthetic import render_thumbnail

runner = CliRunner()
# "now" fixed when the tests start: otherwise it moves with the clock, and predictions compared
# across calls differ when they straddle a minute
VIDEO = VideoInput(title="minecraft hardcore day 12", subscribers=50_000, category_id="20",
                   duration_s=900, recent_video_views=[12_000, 8_000, 20_000],
                   as_of=datetime.now(timezone.utc))  # fmt: skip


@pytest.fixture(scope="module")
def predictor(trained):
    return Predictor.load(trained[0])


@pytest.fixture
def thumbs(tmp_path):
    paths = []
    for i, (bright, sat) in enumerate([(0.2, 0.1), (1.0, 0.9), (0.6, 0.5)]):
        path = tmp_path / f"t{i}.jpg"
        render_thumbnail(bright, sat, i % 2, path)
        paths.append(str(path))
    return paths


def test_plan_combines_every_tool_and_never_recommends_worse(predictor, thumbs):
    video = VideoInput(**{**VIDEO.__dict__, "thumbnail_path": thumbs[0]})
    plan = make_plan(predictor, video, extra_titles=["My own idea"], thumbnails=thumbs[1:],
                     timezone_name="Asia/Tokyo")  # fmt: skip
    assert plan.best_prediction.median >= plan.draft_prediction.median
    assert plan.uplift >= 1
    assert "My own idea" in set(plan.titles["title"])
    assert len(plan.slots) == 7 * 24
    if predictor.features.uses_thumbnails:
        assert set(plan.thumbnails["thumbnail"]) == set(thumbs)
    if plan.best is not video:
        # the combined pick is predicted jointly, not as a product of separate gains
        alone = predictor.predict(plan.best)[0]
        assert plan.best_prediction.median == pytest.approx(alone.median, rel=1e-4)
        if plan.best.published_at is not None:  # the slot is only kept when it helps
            assert plan.best.published_at.tzinfo is not None
    page = plan_html(plan)
    assert "<title>Video Plan</title>" in page and "What to change" in page
    json.dumps(plan.to_dict(), default=str)


def test_plan_keeps_draft_when_nothing_beats_it(predictor, monkeypatch):
    real = Predictor.predict

    def every_change_loses(self, videos):
        preds = real(self, videos)
        if isinstance(videos, list) and len(videos) <= 8:  # the final search over changes
            return [p if v == VIDEO else type(p)(p.low, 0.0, p.high, p.coverage)
                    for v, p in zip(videos, preds, strict=True)]  # fmt: skip
        return preds

    monkeypatch.setattr(Predictor, "predict", every_change_loses)
    plan = make_plan(predictor, VIDEO)
    assert plan.best is VIDEO and plan.uplift == 1
    assert plan.changes()[0].startswith("Keep the draft")
    assert plan.uplift_by_lever().empty
    assert "already the best" in plan_html(plan)


def test_uplift_is_split_exactly_between_the_changes(predictor):
    plan = make_plan(predictor, VIDEO, timezone_name="Europe/Berlin")
    if plan.best is VIDEO:
        pytest.skip("nothing beat the draft on this model")
    levers = plan.uplift_by_lever()
    # Shapley shares multiply to the whole uplift (in log space they add up exactly)
    ex = plan.uplift_explanation
    assert ex.baseline_views == pytest.approx(plan.draft_prediction.median, rel=1e-4)
    assert ex.predicted_views == pytest.approx(plan.best_prediction.median, rel=1e-4)
    assert levers["factor"].prod() == pytest.approx(
        (ex.predicted_views + 1) / (ex.baseline_views + 1), rel=1e-3
    )
    # the adopted set of changes is the best subset, so dropping any one can only lose views
    assert set(plan.skip_cost) <= {"title", "thumbnail", "publish time"}
    assert all(c >= 1 for c in plan.skip_cost.values())


def test_explain_against_a_reference_video(predictor):
    other = VideoInput(**{**VIDEO.__dict__, "title": "A completely different title"})
    ex = predictor.explain(other, reference=VIDEO)
    assert ex.baseline_views == pytest.approx(predictor.predict(VIDEO)[0].median, rel=1e-4)
    changed = ex.effects.set_index("group")["log_effect"]
    assert (changed.drop(["title text", "title style"]).abs() < 1e-6).all()


def test_plan_cli(trained, tmp_path):
    model, _ = trained
    out = tmp_path / "plan.html"
    args = ["plan", "--title", "Weekly Update", "--subscribers", "20000", "--alt-title",
            "Weekly Update #12", "--timezone", "Europe/London", "--model", str(model),
            "--html", str(out)]  # fmt: skip
    r = runner.invoke(app, args)
    assert r.exit_code == 0, r.output
    assert "What to change" in r.output and out.exists()
    r = runner.invoke(app, [*args[:-2], "--json"])
    assert r.exit_code == 0, r.output
    data = json.loads(r.output)
    assert data["best_prediction"]["median"] >= data["draft_prediction"]["median"]
    assert len(data["top_slots"]) == 5


def test_plan_api(trained, thumbs):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from ytviews.api import create_app

    client = TestClient(create_app(trained[0]))
    b64 = [base64.b64encode(Path(p).read_bytes()).decode() for p in thumbs]
    video = {"title": "Weekly Update", "subscribers": 20000, "thumbnail_base64": b64[0]}
    body = {"video": video,
            "alt_titles": ["Weekly Update #12"], "alt_thumbnails_base64": b64[1:],
            "timezone": "America/New_York"}  # fmt: skip
    r = client.post("/plan", json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["draft"]["thumbnail"] == "draft"
    assert out["best"]["thumbnail"] in {"draft", "alt 1", "alt 2"}
    assert "/tmp" not in r.text and "thumbnail-" not in r.text  # no server temp paths leak
    if out["thumbnails"]:
        assert {t["thumbnail"] for t in out["thumbnails"]} == {"draft", "alt 1", "alt 2"}
    bad = client.post("/plan", json=body | {"timezone": "Mars/Base"})
    assert bad.status_code == 422
    llm = client.post("/plan", json=body | {"use_llm": True})
    assert llm.status_code == 403


def test_live_uploads_in_channel_report(predictor, synthetic_db):
    with VideoStore(synthetic_db) as store:
        df = store.load_dataset(all_snapshots=False)
    df = attach_thumbnails(df, thumbnail_dir_for(synthetic_db))
    age = (df["fetched_at"] - df["published_at"]).dt.total_seconds() / 86400
    channel = df[age < 14]["channel_id"].value_counts().index[0]
    live = live_uploads(predictor, df, channel)
    assert len(live) >= 1 and (live["age_days"] < 14).all()
    assert (live["median"] >= live["views"]).all()  # cumulative views never go down
    assert (live["low"] <= live["median"]).all() and (live["median"] <= live["high"]).all()
    at = df["fetched_at"].max().to_pydatetime()  # the synthetic store's "now"
    assert "Still growing" in channel_report_html(predictor, df, channel, now=at)
    old = df.assign(fetched_at=df["published_at"] + pd.Timedelta(days=400))
    assert live_uploads(predictor, old, channel).empty


def _retrain_quickly(model):
    """Shrink the saved training settings `update` reuses, so the retrain takes seconds."""
    meta = json.loads((model / "meta.json").read_text())
    meta["train_config"].update(ensemble=1, epochs=8, patience=3)
    (model / "meta.json").write_text(json.dumps(meta))
    return meta["train_config"]


def test_update_retrains_and_writes_reports(trained, synthetic_db, tmp_path):
    model = tmp_path / "model"
    shutil.copytree(trained[0], model)
    quick = _retrain_quickly(model)
    with VideoStore(synthetic_db) as store:
        channel = store.load_dataset(all_snapshots=False)["channel_id"].iloc[0]
    reports = tmp_path / "reports"
    args = ["update", "--db", str(synthetic_db), "--model", str(model), "--no-fetch",
            "--no-enrich", "--reports", str(reports), "--channel", channel]  # fmt: skip
    r = runner.invoke(app, [*args, "--retrain", "never"])
    assert r.exit_code == 0, r.output
    assert "no retraining needed" in r.output
    assert (reports / "model-report.html").exists()
    assert (reports / f"channel-{channel}.html").exists()
    assert (reports / f"digest-{channel}.md").read_text().startswith("# ")

    before = json.loads((model / "meta.json").read_text())["created_at"]
    r = runner.invoke(app, [*args, "--retrain", "always"])
    assert r.exit_code == 0, r.output
    assert "can't compare" in r.output  # all synthetic videos predate the current model
    meta = json.loads((model / "meta.json").read_text())
    assert meta["created_at"] != before
    assert not (tmp_path / ".model-candidate").exists()
    assert not (tmp_path / ".model-retired").exists()
    assert meta["train_config"] == quick  # the previous model's settings are reused

    r = runner.invoke(app, [*args, "--retrain", "sometimes"])
    assert r.exit_code != 0


def test_pulse_fetches_and_forecasts_latest_uploads(predictor):
    from datetime import datetime, timedelta, timezone

    from conftest import FakeYouTube

    from ytviews.channel_report import pulse
    from ytviews.youtube import YouTubeClient

    class Recent(FakeYouTube):
        def video_item(self, vid):
            item = FakeYouTube.video_item(vid)
            age = timedelta(days=0.5 + 2 * int(vid[1:]))  # v000 is the newest
            item["snippet"]["publishedAt"] = (datetime.now(timezone.utc) - age).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            )
            return item

    client = YouTubeClient(service=Recent(n_uploads=30))
    live = pulse(predictor, client, "UC1", n=4, horizon_days=30)
    assert list(live["title"]) == ["Video v000", "Video v001", "Video v002", "Video v003"]
    assert (live["median"] >= live["views"]).all()
    assert client.quota_used <= 5


def test_pulse_cli_prints_a_line_per_upload(trained, monkeypatch):
    from datetime import datetime, timedelta, timezone

    from conftest import FakeYouTube

    from ytviews import cli
    from ytviews.youtube import YouTubeClient

    class Recent(FakeYouTube):
        def video_item(self, vid):
            item = FakeYouTube.video_item(vid)
            age = timedelta(days=0.5 + 2 * int(vid[1:]))
            item["snippet"]["publishedAt"] = (datetime.now(timezone.utc) - age).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            )
            return item

    service = Recent(n_uploads=30)
    monkeypatch.setattr(cli, "_client", lambda quota_budget: YouTubeClient(service=service))
    r = runner.invoke(app, ["pulse", "--channel-id", "UC1", "--model", str(trained[0]), "--n", "3"])
    assert r.exit_code == 0, r.output
    assert "pace" in r.output and "Video v000" in r.output and "quota units" in r.output
    assert r.output.count("Video v") == 3

    service.uploads = []  # a channel with nothing recent
    r = runner.invoke(app, ["pulse", "--channel-id", "UC1", "--model", str(trained[0])])
    assert r.exit_code == 0, r.output
    assert "No uploads younger" in r.output


def test_title_terms_find_words_that_beat_expectations():
    from ytviews.analysis import title_terms

    titles = [f"Honest review {i}" for i in range(5)] + [f"Weekly vlog {i}" for i in range(7)]
    factor = [3.0] * 5 + [0.8] * 7
    terms = title_terms(pd.DataFrame({"title": titles, "factor": factor}))
    by_term = terms.set_index("term")["lift"]
    assert by_term["honest"] > 1 > by_term["weekly"]
    assert "the" not in by_term.index
    assert title_terms(pd.DataFrame({"title": ["a"], "factor": [1.0]})).empty


def test_schedule_puts_one_video_per_day_and_beats_any_fixed_order(predictor):
    from datetime import datetime, timezone

    from ytviews.planner import schedule

    titles = ["Minecraft Hardcore Ep. 12", "I Survived 100 Days", "Quick Tip #shorts"]
    videos = [VideoInput(**{**VIDEO.__dict__, "title": t}) for t in titles]
    start = datetime(2026, 1, 5, 9, tzinfo=timezone.utc)
    plan = schedule(predictor, videos, timezone_name="UTC", days=4, start=start)
    assert sorted(plan["title"]) == sorted(titles)
    assert plan["published_at"].dt.date.is_unique  # at most one upload per day
    assert (plan["vs_own_best"] <= 1 + 1e-9).all()
    # the assignment is optimal: no swap of two videos' days does better
    by_title = {r.title: r for r in plan.itertuples()}
    total = np.log1p(plan["median"]).sum()
    for a, b in [(titles[0], titles[1]), (titles[1], titles[2])]:
        va = VideoInput(**{**VIDEO.__dict__, "title": a, "published_at": by_title[b].published_at})
        vb = VideoInput(**{**VIDEO.__dict__, "title": b, "published_at": by_title[a].published_at})
        swapped = [p.median for p in predictor.predict([va, vb])]
        rest = sum(np.log1p(r.median) for t, r in by_title.items() if t not in (a, b))
        assert np.log1p(swapped).sum() + rest <= total + 1e-6
    many = schedule(predictor, videos * 3, days=7, start=start)
    assert len(many) == 9 and many["published_at"].dt.date.is_unique
    with pytest.raises(ValueError):
        schedule(predictor, [])


def test_schedule_and_stored_track_cli(trained, synthetic_db, tmp_path):
    model, _ = trained
    src = tmp_path / "planned.csv"
    src.write_text("title,subscribers\nA video,1000\nAnother video,1000\n")
    out = tmp_path / "schedule.csv"
    r = runner.invoke(app, ["schedule", str(src), "--model", str(model), "--out", str(out)])
    assert r.exit_code == 0, r.output
    assert len(pd.read_csv(out)) == 2

    with VideoStore(synthetic_db) as store:
        df = store.load_dataset(all_snapshots=False)
    vid = df.sort_values("published_at")["video_id"].iloc[-1]
    r = runner.invoke(app, ["track", "--video-id", vid, "--db", str(synthetic_db),
                            "--model", str(model)])  # fmt: skip
    assert r.exit_code == 0, r.output
    assert "(stored)" in r.output and "Forecast:" in r.output
    r = runner.invoke(app, ["track", "--video-id", "nope", "--db", str(synthetic_db),
                            "--model", str(model)])  # fmt: skip
    assert r.exit_code != 0
    assert runner.invoke(app, ["track", "--model", str(model)]).exit_code != 0


def test_thumbnail_tips_rank_edits_against_the_original(predictor, thumbs, tmp_path):
    from ytviews.planner import THUMBNAIL_EDITS, thumbnail_tips

    if not predictor.features.uses_thumbnails:
        pytest.skip("fixture model has no thumbnail input")
    tips = thumbnail_tips(predictor, VIDEO, thumbs[0], tmp_path / "edits")
    assert len(tips) == len(THUMBNAIL_EDITS) + 1
    assert tips.loc[tips["edit"] == "original", "vs_original"].iloc[0] == pytest.approx(1.0)
    assert tips["median"].is_monotonic_decreasing
    assert len(list((tmp_path / "edits").glob("*.jpg"))) == len(THUMBNAIL_EDITS)
    # the synthetic data rewards brighter, more saturated, higher-contrast thumbnails
    by = tips.set_index("edit")["median"]
    assert by["brighter, more contrast and saturation"] > by["darker"]


def test_thumbnail_tips_cli(trained, thumbs, tmp_path):
    out = tmp_path / "keep"
    r = runner.invoke(app, ["thumbnail-tips", thumbs[0], "--title", "Weekly Update",
                            "--model", str(trained[0]), "--save", str(out)])  # fmt: skip
    assert r.exit_code == 0, r.output
    assert "<- yours" in r.output and "not a guarantee" in r.output
    assert any(out.glob("*.jpg"))
    assert runner.invoke(app, ["thumbnail-tips", "missing.jpg", "--title", "x",
                               "--model", str(trained[0])]).exit_code != 0  # fmt: skip


def test_recorded_plans_are_linked_and_reviewed(predictor, trained, synthetic_db, tmp_path):
    import copy

    from ytviews.planner import record_plan, review_plans, summarise_review

    db = tmp_path / "plans.db"
    shutil.copy(synthetic_db, db)
    with VideoStore(db) as store:
        latest = store.load_dataset(all_snapshots=False)
        newest = latest.sort_values("published_at").iloc[::-1]
        video, other = newest.iloc[0], newest.iloc[1]

        def draft_for(v):
            return VideoInput(title=v["title"].lower() + "!", subscribers=50_000,
                              category_id=str(v["category_id"]))  # fmt: skip

        # with a stored trajectory and a channel; without either (an older-style plan)
        planned = record_plan(store, make_plan(predictor, draft_for(video)), predictor=predictor,
                              channel_id=video["channel_id"], model="m")  # fmt: skip
        no_channel = record_plan(store, make_plan(predictor, draft_for(other)))
        pending = record_plan(store, make_plan(predictor, VIDEO))
        made = (other["published_at"] - pd.Timedelta(days=2)).isoformat()
        store.conn.execute("UPDATE plans SET created_at = ?", (made,))
        store.conn.commit()

        table = review_plans(predictor, store, latest).set_index("plan_id")
        first = table.loc[planned]
        assert first["video_id"] == video["video_id"]  # matched by title, case and "!" ignored
        assert first["views"] == video["views"]
        assert first["source"] == "when planned"  # scored on what the plan predicted
        assert first["status"] in {"within the range", "above the range", "below the range"}
        assert first["low"] <= first["predicted"] <= first["high"]
        # a plan without a channel still links (NULL channel_id reads back as NaN)
        assert table.loc[no_channel, "video_id"] == other["video_id"]
        assert table.loc[no_channel, "source"] == "current model"
        assert table.loc[pending, "status"] == "not published yet"
        assert summarise_review(table.reset_index())["reviewed"] == 2

        # the stored trajectory doesn't need (or depend on) the current model
        alone = review_plans(None, store, latest).set_index("plan_id")
        assert alone.loc[planned, "predicted"] == first["predicted"]
        assert alone.loc[no_channel, "status"] == "needs a model to review"
        likes = copy.copy(predictor)
        likes.meta = dict(predictor.meta, target="likes")
        with pytest.raises(ValueError, match="views model"):
            review_plans(likes, store, latest)

        with pytest.raises(ValueError, match="not in the database"):
            store.link_plan(pending, "no-such-video")
        with pytest.raises(ValueError, match="already linked"):
            store.link_plan(pending, video["video_id"])

    r = runner.invoke(app, ["plans", "--db", str(db)])
    assert r.exit_code == 0 and video["video_id"] in r.output, r.output
    r = runner.invoke(app, ["plans", "--review", "--db", str(db), "--model", str(trained[0])])
    assert r.exit_code == 0 and "published and collected" in r.output, r.output
    r = runner.invoke(app, ["plans", "--link", str(pending), "nope", "--db", str(db)])
    assert r.exit_code != 0 and "not in the database" in r.output, r.output
    r = runner.invoke(app, ["update", "--db", str(db), "--model", str(trained[0]), "--no-fetch",
                            "--no-enrich", "--retrain", "never",
                            "--reports", str(tmp_path / "reports")])  # fmt: skip
    assert r.exit_code == 0 and "Recorded plans" in r.output and "3 plans" in r.output, r.output


def test_plan_titles_that_normalise_to_nothing_are_not_linked(predictor, tmp_path):
    from ytviews.planner import link_plans, record_plan

    with VideoStore(tmp_path / "e.db") as store:
        record_plan(store, make_plan(predictor, VideoInput(title="🔥🔥🔥", subscribers=1000)))
        latest = pd.DataFrame({
            "video_id": ["v1"], "title": ["!!!"], "channel_id": ["c"],
            "published_at": [pd.Timestamp.now(tz="UTC")],
        })  # fmt: skip
        assert link_plans(store, latest) == 0


def test_video_input_from_json_ignores_unknown_fields():
    text = VIDEO.to_json()[:-1] + ', "field_from_a_future_version": 1}'
    assert VideoInput.from_json(text) == VIDEO


def test_plan_record_cli(trained, tmp_path):
    db = tmp_path / "rec.db"
    r = runner.invoke(app, ["plan", "--title", "Weekly Update", "--subscribers", "20000",
                            "--record", "--db", str(db), "--model", str(trained[0])])  # fmt: skip
    assert r.exit_code == 0 and "Recorded as plan 1" in r.output, r.output
    with VideoStore(db) as store:
        assert len(store.plans()) == 1


def test_update_retrains_a_model_from_an_older_feature_set(trained, synthetic_db, tmp_path):
    import joblib

    model = tmp_path / "model"
    shutil.copytree(trained[0], model)
    _retrain_quickly(model)
    fb = joblib.load(model / "features.joblib")
    fb.feature_names_ = [c for c in fb.feature_names_ if not c.startswith("dow_")]  # as before
    joblib.dump(fb, model / "features.joblib")
    args = ["update", "--db", str(synthetic_db), "--model", str(model), "--no-fetch",
            "--no-enrich", "--reports", str(tmp_path / "reports")]  # fmt: skip
    r = runner.invoke(app, [*args, "--retrain", "never"])
    assert r.exit_code != 0 and "must be retrained" in r.output
    r = runner.invoke(app, [*args, "--retrain", "auto"])
    assert r.exit_code == 0, r.output
    assert "older feature set" in r.output
    assert not joblib.load(model / "features.joblib").outdated
    assert not (tmp_path / ".model-candidate").exists()


def test_update_retrains_a_model_that_no_longer_loads(trained, synthetic_db, tmp_path):
    from ytviews.predictor import Predictor, model_is_outdated

    model = tmp_path / "model"
    shutil.copytree(trained[0], model)
    _retrain_quickly(model)
    (model / "features.joblib").write_bytes(b"saved by a ytviews whose classes changed")
    assert model_is_outdated(model)  # doctor and models flag it
    args = ["update", "--db", str(synthetic_db), "--model", str(model), "--no-fetch",
            "--no-enrich", "--reports", str(tmp_path / "reports")]  # fmt: skip
    r = runner.invoke(app, [*args, "--retrain", "never"])
    assert r.exit_code != 0 and "must be retrained" in r.output
    r = runner.invoke(app, [*args, "--retrain", "auto"])
    assert r.exit_code == 0, r.output
    assert "could not be loaded" in r.output
    Predictor.load(model)  # works again
    assert not (tmp_path / ".model-candidate").exists()
    assert not (tmp_path / ".model-retired").exists()


def test_only_incompatible_saves_count_as_outdated():
    import pickle

    from ytviews.predictor import is_incompatible_save

    assert is_incompatible_save(pickle.UnpicklingError("bad"))
    assert is_incompatible_save(AttributeError("Can't get attribute 'OldEncoder'"))
    assert is_incompatible_save(ModuleNotFoundError("gone", name="ytviews.old_module"))
    assert is_incompatible_save(RuntimeError("Error(s) in loading state_dict for ViewsNet"))
    assert is_incompatible_save(TypeError("__init__() missing 1 required positional argument"))
    # a private module an upgraded (installed) package dropped
    assert is_incompatible_save(ModuleNotFoundError("x", name="sklearn.ensemble._gb_losses"))
    # a package missing on this machine, memory, a bad setting: retraining wouldn't help
    assert not is_incompatible_save(ModuleNotFoundError("no lightgbm", name="lightgbm"))
    assert not is_incompatible_save(ImportError("onnxruntime"))
    assert not is_incompatible_save(MemoryError())
    assert not is_incompatible_save(ValueError("YTVIEWS_BACKEND must be torch or onnx"))
    import json

    try:
        json.loads("")  # an empty meta.json, left by an interrupted save
    except json.JSONDecodeError as exc:
        assert is_incompatible_save(exc)
    assert is_incompatible_save(ValueError("unsupported pickle protocol: 6"))
    assert is_incompatible_save(type("LightGBMError", (Exception,), {})("model format"))


def test_update_explains_a_missing_package_instead_of_retraining(trained, synthetic_db, tmp_path,
                                                                 monkeypatch):  # fmt: skip
    from ytviews import predictor

    model = tmp_path / "model"
    shutil.copytree(trained[0], model)
    before = (model / "model.pt").read_bytes()

    def missing(*a, **kw):
        raise ModuleNotFoundError("No module named 'lightgbm'", name="lightgbm")

    monkeypatch.setattr(predictor.Predictor, "load", classmethod(lambda c, *a, **k: missing()))
    args = ["update", "--db", str(synthetic_db), "--model", str(model), "--no-fetch",
            "--no-enrich", "--reports", str(tmp_path / "r")]  # fmt: skip
    r = runner.invoke(app, args)
    assert r.exit_code != 0
    plain = re.sub(r"\x1b\[[0-9;]*m", "", r.output)  # CI's terminal adds colours
    text = " ".join(plain.replace("│", " ").split())  # and the error box wraps lines
    assert "Install the missing package (lightgbm)" in text and "Traceback" not in text
    assert (model / "model.pt").read_bytes() == before  # untouched


def test_a_two_week_schedule_across_spring_forward_keeps_every_day(trained):
    from datetime import datetime, timezone

    from ytviews.planner import schedule
    from ytviews.predictor import Predictor, VideoInput

    p = Predictor.load(trained[0])
    videos = [VideoInput(title=f"Video {i}", subscribers=50_000) for i in range(8)]
    # 23:30 in New York on 7 March 2027; clocks go forward a week later, on 14 March
    start = datetime(2027, 3, 8, 4, 30, tzinfo=timezone.utc)
    plan = schedule(p, videos, timezone_name="America/New_York", days=8, start=start)
    days = sorted(
        pd.Timestamp(t).tz_convert("America/New_York").date() for t in plan["published_at"]
    )
    assert len(days) == 8 and len(set(days)) == 8  # one per day; 15 March is not skipped


def test_publish_slots_differ_only_in_hour_and_day_not_in_the_gap(trained):
    from ytviews.predictor import Predictor, VideoInput

    p = Predictor.load(trained[0])
    v = VideoInput(title="t", subscribers=50_000, recent_video_views=[1e4, 2e4],
                   recent_video_age_days=[1.0, 8.0])  # fmt: skip
    rows = []
    real = p.predict

    def spy(videos):
        rows.extend(x.to_row()["gap_days"] for x in videos)
        return real(videos)

    p.predict = spy
    p.publish_times(v, "UTC")
    assert max(rows) - min(rows) < 1e-9  # one gap for every slot, not 1 to 8 days


def test_plan_credits_a_new_publish_time_to_publish_time(trained):
    from datetime import datetime, timedelta, timezone

    from ytviews.planner import make_plan
    from ytviews.predictor import Predictor, VideoInput

    p = Predictor.load(trained[0])
    v = VideoInput(title="I built a castle", subscribers=50_000, recent_video_views=[1e4, 2e4],
                   recent_video_age_days=[2.0, 9.0],
                   published_at=datetime.now(timezone.utc) + timedelta(hours=1))  # fmt: skip
    plan = make_plan(p, v)
    # the gap is the draft's (2 days + the hour until it goes up), whichever slot wins
    assert abs(plan.draft.days_since_last_upload - (2.0 + 1 / 24)) < 1e-3
    assert plan.best.days_since_last_upload == plan.draft.days_since_last_upload
    if plan.uplift_explanation is not None:
        effects = plan.uplift_explanation.effects.set_index("group")["log_effect"]
        history = effects.get("channel history", 0.0)
        assert abs(history) < 1e-9  # no share of a publish-time change lands on the gap
