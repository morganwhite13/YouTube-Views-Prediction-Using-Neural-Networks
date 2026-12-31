"""Round 108: report labels follow the model (its range, its target), undefined metrics show
as a dash, and a NaN prediction no longer breaks the HTML report."""

import copy

import numpy as np
import pandas as pd

from ytviews.pipeline import render_report
from ytviews.report_html import render_html, scatter_svg


def _meta(trained, **changes):
    meta = copy.deepcopy(trained[1])
    meta["train_config"]["quantiles"] = [0.05, 0.5, 0.95]
    meta["target"] = "comments"
    best = min(meta["metrics"], key=lambda k: meta["metrics"][k]["mae_log"])
    meta["metrics"][best] |= {"r2_log": float("nan"), "spearman": float("nan")}
    return meta | changes


def test_report_md_uses_the_models_range_and_target(trained):
    md = render_report(_meta(trained))
    assert "p5-p95 coverage" in md and "p10-p90" not in md  # was always p10-p90
    assert "target 90%" in md  # was 80%
    assert "true comments count" in md  # was "view count"
    assert "nan" not in md and "| – |" in md  # was "| nan | nan |"
    assert "| group | snapshots |" in md  # rows are snapshots, not videos


def test_html_report_shows_a_dash_for_an_undefined_rank_correlation(trained):
    page = render_html(_meta(trained), pd.read_csv(trained[0] / "test_predictions.csv"))
    assert ">nan<" not in page  # was the headline tile
    assert "log of comments" in page and "test snapshot" in page


def test_a_nan_prediction_does_not_break_the_scatter(trained):
    preds = pd.read_csv(trained[0] / "test_predictions.csv")
    preds.loc[preds.index[:3], ["pred_low", "pred_median", "pred_high"]] = np.nan
    assert scatter_svg(preds).startswith("<svg")  # was ValueError: cannot convert NaN
    preds[["pred_low", "pred_median", "pred_high"]] = np.nan
    assert scatter_svg(preds) == ""  # nothing to draw
