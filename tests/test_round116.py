"""Round 116: the CLI refuses non-finite or negative numbers with a message, prints strict
JSON, and an explanation's average video is never a negative count."""

import json

import pytest
from typer.testing import CliRunner

from ytviews.cli import _json, app

runner = CliRunner()


@pytest.mark.parametrize("args", [
    ["predict", "--title", "x", "--days", "inf"],
    ["predict", "--title", "x", "--days", "nan"],
    ["predict", "--title", "x", "--duration", "-1"],
    ["predict", "--title", "x", "--subscribers", "inf"],
    ["predict", "--title", "x", "--recent-views", "100,inf"],
    ["explain", "--title", "x", "--duration", "-1"],
    ["track", "--title", "x", "--views", "100", "--hours", "inf"],
    ["track", "--title", "x", "--views", "100", "--hours", "nan"],
    ["track", "--title", "x", "--views", "-5", "--hours", "24"],
])  # fmt: skip
def test_bad_numbers_get_a_message_not_a_traceback(trained, args):
    r = runner.invoke(app, [*args, "--model", str(trained[0])])
    assert r.exit_code == 2, r.output  # a usage error (was a traceback or a NaN forecast)
    assert "must be" in r.output


def test_json_output_is_strict():
    text = _json({"median": float("nan"), "rows": [{"high": float("inf")}, {"low": 1.0}]})
    assert json.loads(text) == {"median": None, "rows": [{"high": None}, {"low": 1.0}]}


def test_the_average_video_is_never_negative(trained):
    from types import SimpleNamespace

    import numpy as np

    from ytviews import explain
    from ytviews.predictor import Predictor, VideoInput

    p = Predictor.load(trained[0])
    real = p.regressor.predict
    p.regressor = SimpleNamespace(predict=lambda batch: real(batch) * 0 - 0.2)  # log1p < 0
    ex = explain.explain(p, VideoInput(title="x", subscribers=10))
    assert ex.baseline_views == 0 and ex.predicted_views == 0  # was -0.18
    assert np.isfinite(ex.effects["factor"]).all()
