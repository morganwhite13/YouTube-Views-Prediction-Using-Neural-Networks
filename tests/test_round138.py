"""Round 138: the reports. A model whose predictions weren't numbers shows "–" (not "nan×",
"nan higher"); a blend that gave the network 0% isn't called a neural network; the held-out
share is what was counted; encoders the scores were measured with are named when they differ
from the saved model's; an earlier run's report files don't outlive it."""

import copy
import json
import math

from ytviews.pipeline import render_model_card, render_report
from ytviews.report_html import render_html


def _meta(trained):
    return json.loads((trained[0] / "meta.json").read_text())


def _nan_meta(trained):
    meta = copy.deepcopy(_meta(trained))
    from ytviews.evaluate import OURS_NAME

    ours = meta["metrics"][OURS_NAME]
    for k in ("mae_log", "median_factor_error", "within_2x", "interval_coverage", "spearman"):
        ours[k] = math.nan
    return meta


def test_unscorable_metrics_print_as_a_dash(trained):
    meta = _nan_meta(trained)
    for page in (render_html(meta), render_report(meta), render_model_card(meta)):
        assert "nan" not in page.lower().replace("nanosecond", "")  # was "nan×", "nan%"
    assert "higher than the best baseline" not in render_html(meta)


def test_a_zero_weight_blend_is_not_called_a_network(trained):
    meta = copy.deepcopy(_meta(trained))
    meta["blend_weight"] = 0.0
    page = render_html(meta)
    assert "A LightGBM model that predicts" in page and "What the model relies on" in page
    assert "LightGBM (the blend gave the network 0%" in render_model_card(meta)


def test_held_out_counts_and_encoder_differences_are_reported(trained):
    meta = _meta(trained)
    assert "held_out" in meta and "evaluated_with" in meta
    h = meta["held_out"]
    assert f"{h['videos']:,} of {h['of_videos']:,} videos held out" in render_html(meta)
    changed = copy.deepcopy(meta)
    changed["evaluated_with"]["image_encoder"] = "none"
    changed["image_encoder"] = "stats"
    assert "the scores were measured with image none" in render_model_card(changed)
    old = copy.deepcopy(meta)
    del old["held_out"]
    old["split"] = "channel"
    assert "of channels held out" in render_report(old)  # was "of videos" for every split


def test_an_earlier_runs_reports_do_not_outlive_it(synthetic_df, tmp_path, monkeypatch):
    from ytviews import pipeline
    from ytviews.train import TrainConfig

    out = tmp_path / "m"
    out.mkdir()
    (out / "report.png").write_bytes(b"the previous model's plot")
    monkeypatch.setattr(pipeline, "_maybe_plot", lambda *a, **k: None)  # no matplotlib
    pipeline.run_experiment(synthetic_df, out, text_encoder="tfidf", image_encoder="none",
                            config=TrainConfig(ensemble=1, epochs=3, patience=2),
                            log=lambda _: None)  # fmt: skip
    assert not (out / "report.png").exists()
