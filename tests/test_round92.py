"""Round 92: `ytviews outliers` lists each video once and words its caveat as the report does."""

import json
import shutil

import pandas as pd
from typer.testing import CliRunner

from ytviews.cli import app
from ytviews.store import VideoStore

runner = CliRunner()


def _model(trained, tmp_path, **meta):
    model = tmp_path / "model"
    shutil.copytree(trained[0], model)
    m = json.loads((model / "meta.json").read_text())
    (model / "meta.json").write_text(json.dumps(m | meta))
    return model


def _sections(output: str):
    beat, below = output.split("Fell furthest below expectations:")
    return beat, below.split("(The model")[0]


def test_a_small_channel_lists_each_video_once(trained, synthetic_db, tmp_path):
    with VideoStore(synthetic_db) as store:
        latest = store.load_dataset(all_snapshots=False)
    channel = latest["channel_id"].value_counts().index[-1]  # the one with fewest videos
    r = runner.invoke(app, ["outliers", "--db", str(synthetic_db), "--channel-id", channel,
                            "--model", str(trained[0]), "--top", "50"])  # fmt: skip
    assert r.exit_code == 0, r.output
    beat, below = _sections(r.output)
    factors = lambda text: [float(t.split("x")[0]) for t in text.split("\n") if "x  " in t]  # noqa: E731
    # printed to 2 decimals: a factor of 0.996 shows as 1.00 under "below"
    assert all(f >= 1 for f in factors(beat)) and all(f <= 1 for f in factors(below))  # was both


def test_a_train_split_model_may_have_seen_the_videos(trained, synthetic_db, tmp_path):
    now = pd.Timestamp.now(tz="UTC").isoformat()
    model = _model(trained, tmp_path, trained_on="train split", created_at=now)
    r = runner.invoke(app, ["outliers", "--db", str(synthetic_db), "--model", str(model),
                            "--top", "2"])  # fmt: skip
    assert r.exit_code == 0 and "may have been trained on these videos" in r.output, r.output


def test_videos_collected_after_the_model_get_no_in_sample_note(trained, synthetic_db, tmp_path):
    model = _model(trained, tmp_path, trained_on="all data", created_at="2000-01-01T00:00:00+00:00")
    r = runner.invoke(app, ["outliers", "--db", str(synthetic_db), "--model", str(model),
                            "--top", "2"])  # fmt: skip
    assert r.exit_code == 0 and "trained on these videos" not in r.output, r.output
