"""Round 74: retraining keeps the requested encoders; a channel split tolerates missing ids."""

import json
import shutil

import pandas as pd
from typer.testing import CliRunner

from ytviews.cli import app
from ytviews.evaluate import split_frame


def test_a_channel_split_with_videos_lacking_a_channel_id():
    df = pd.DataFrame({"video_id": [f"v{i}" for i in range(20)],
                       "channel_id": [None, "UCa", "UCb", None] * 5})  # fmt: skip
    tr, te = split_frame(df, "channel", test_size=0.3, seed=0)
    assert len(tr) + len(te) == 20 and len(te) > 0
    assert not set(df["channel_id"].iloc[tr].dropna()) & set(df["channel_id"].iloc[te].dropna())


def test_update_retrains_with_the_requested_image_encoder(trained, synthetic_db, tmp_path,
                                                          monkeypatch):  # fmt: skip
    import ytviews.pipeline as pipeline

    model = tmp_path / "model"
    shutil.copytree(trained[0], model)
    meta = json.loads((model / "meta.json").read_text())
    # the first run had no thumbnails cached: the resolved kind is "none", the request "auto"
    meta |= {"image_encoder": "none", "requested": {"image_encoder": "auto"}}
    (model / "meta.json").write_text(json.dumps(meta))
    seen = {}

    def fake_run(df, out_dir, **kw):
        seen.update(kw)
        raise SystemExit(0)  # stop before training

    monkeypatch.setattr(pipeline, "run_experiment", fake_run)
    CliRunner().invoke(app, ["update", "--db", str(synthetic_db), "--model", str(model),
                             "--no-fetch", "--no-enrich", "--retrain", "always"])  # fmt: skip
    assert seen.get("image_encoder") == "auto"


def test_the_saved_meta_records_the_request(trained):
    meta = json.loads((trained[0] / "meta.json").read_text())
    assert "requested" in meta and "image_encoder" in meta["requested"]
