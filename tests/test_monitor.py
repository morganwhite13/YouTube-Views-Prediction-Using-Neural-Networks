import pandas as pd

from ytviews.monitor import monitor
from ytviews.predictor import Predictor


def test_monitor_scores_only_newer_videos(trained, synthetic_df):
    model, _ = trained
    p = Predictor.load(model)
    # The fixture model was trained "now", after every synthetic video: nothing to score yet.
    assert monitor(p, synthetic_df).verdict == "no new videos yet"

    cutoff = synthetic_df["published_at"].quantile(0.8)
    result = monitor(p, synthetic_df, since=cutoff)
    newer = synthetic_df.loc[synthetic_df["published_at"] > cutoff, "video_id"].nunique()
    assert result.n_videos == newer > 0
    assert 0 < result.live["mae_log"] < 3
    assert result.reference is not None
    assert result.weekly["n"].sum() == newer
    assert result.in_sample  # those videos were fetched before the model was trained
    assert result.verdict.startswith("not a fair test")


def test_monitor_accepts_naive_dates(trained, synthetic_df):
    model, _ = trained
    result = monitor(Predictor.load(model), synthetic_df, since="2000-01-01")
    assert result.since.tzinfo is not None
    assert result.n_videos == synthetic_df["video_id"].nunique()
    assert isinstance(result.weekly, pd.DataFrame)


def test_monitor_verdicts_cover_every_case():
    import pandas as pd

    from ytviews.monitor import DEGRADED_RATIO, MonitorResult

    weekly = pd.DataFrame(columns=["week", "n", "mae_log"])
    since = pd.Timestamp("2030-01-01", tz="UTC")
    ref = {"mae_log": 0.5}

    def verdict(n=100, live=0.5, reference=ref, in_sample=False):
        live = None if live is None else {"mae_log": live}
        return MonitorResult(since, n, live, reference, weekly, in_sample).verdict

    assert verdict(n=0, live=None) == "no new videos yet"
    assert verdict(reference=None).startswith("no training-time reference")
    assert verdict(in_sample=True).startswith("not a fair test")
    assert verdict(n=10, live=5.0).startswith("too few new videos (10)")  # not "degraded"
    assert verdict(live=0.5 * DEGRADED_RATIO * 1.01).startswith("degraded")
    assert verdict(live=0.5 * DEGRADED_RATIO * 0.99).startswith("healthy")


def test_monitor_cli_prints_live_vs_training_and_json(trained, synthetic_db, synthetic_df):
    import json

    from typer.testing import CliRunner

    from ytviews.cli import app

    model, _ = trained
    cutoff = str(synthetic_df["published_at"].quantile(0.8).date())
    base = ["monitor", "--db", str(synthetic_db), "--model", str(model), "--since", cutoff]
    r = CliRunner().invoke(app, base)
    assert r.exit_code == 0, r.output
    for text in ("Videos published after", "live:", "at training time:", "By publish week:",
                 "Verdict: not a fair test"):  # fmt: skip
        assert text in r.output
    r = CliRunner().invoke(app, [*base, "--json"])
    assert r.exit_code == 0, r.output
    out = json.loads(r.output)
    assert out["new_videos"] > 0 and out["live"]["mae_log"] > 0
    assert out["verdict"].startswith("not a fair test")


def test_monitor_compares_with_a_newest_snapshot_reference(trained, synthetic_df):
    from ytviews.evaluate import OURS_NAME
    from ytviews.monitor import monitor
    from ytviews.predictor import Predictor

    p = Predictor.load(trained[0])
    ref = p.meta["monitor_reference"]  # written at training time, scored as monitor scores
    assert ref["mae_log"] != p.meta["metrics"][OURS_NAME]["mae_log"]
    assert monitor(p, synthetic_df, since="2000-01-01").reference == ref
    del p.meta["monitor_reference"]  # a model saved before: falls back to the old one
    assert monitor(p, synthetic_df, since="2000-01-01").reference == p.meta["metrics"][OURS_NAME]
