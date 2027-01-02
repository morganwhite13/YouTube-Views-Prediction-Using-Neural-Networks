import json

import pandas as pd

from ytviews.evaluate import NN_ONLY_NAME, OURS_NAME
from ytviews.report_html import render_html, scatter_svg


def _blend_meta(trained):
    meta = json.loads((trained[0] / "meta.json").read_text(encoding="utf-8"))
    ours = meta["metrics"][OURS_NAME]
    baselines = [
        m["mae_log"] for k, m in meta["metrics"].items() if k not in (OURS_NAME, NN_ONLY_NAME)
    ]
    best = min(baselines)
    ours["mae_log"] = best - 0.3
    meta["metrics"][NN_ONLY_NAME] = {**ours, "mae_log": ours["mae_log"] + 0.02}
    meta["blend_weight"] = 0.6
    meta["train_config"]["quantiles"] = [0.05, 0.5, 0.95]
    meta["coverage_by_segment"] = {"channel size": {"small": {"n": 400, "coverage": 0.9}}}
    return meta


def test_report_compares_with_real_baselines_and_uses_the_models_quantiles(trained):
    page = render_html(_blend_meta(trained))
    assert page.startswith('<!doctype html>\n<html lang="en">\n<meta charset="utf-8">')
    assert "0.300 lower than the best baseline" in page  # not 0.020 vs the network alone
    assert "p5–p95" in page and "target 90%" in page and "about 90%" in page
    assert "p5, p50 and p95" in page
    assert "<td>90%</td>" in page  # on target for a p5–p95 range: no ⚠


def test_scatter_with_every_value_in_one_decade():
    ones = pd.DataFrame({c: [1, 1, 0] for c in ("views", "pred_median", "pred_low", "pred_high")})
    assert scatter_svg(ones).startswith("<svg")
