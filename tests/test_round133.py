"""Round 133: explanations. A group the video gave no input for is "not given", not an effect
against the average; the OCR thumbnail-title overlap counts as the title's doing; the
reference line says what it is (a video with average inputs)."""

from dataclasses import replace

import numpy as np
import pandas as pd
from typer.testing import CliRunner

from ytviews.cli import app
from ytviews.explain import OCR_TITLE_GROUP, explain, not_given
from ytviews.predictor import Predictor, VideoInput

BARE = VideoInput(title="Weekly Update", subscribers=100_000, category_id="20")


def test_inputs_nobody_gave_have_no_effect(trained):
    p = Predictor.load(trained[0])
    ex = explain(p, BARE)
    effects = ex.effects.set_index("group")
    # (format is given: caption and HD always are, round 167; its duration columns are held)
    for group in ("channel history", "language", "description text"):
        if group in effects.index:
            assert not effects.loc[group, "given"]
            assert effects.loc[group, "log_effect"] == 0  # was a factor for imputed values
    assert effects.loc["channel size", "given"]  # subscribers were given
    # the effects still multiply up from the reference to the prediction
    total = np.exp(effects["log_effect"].sum())
    assert np.isclose((ex.baseline_views + 1) * total, ex.predicted_views + 1, rtol=1e-3)


def test_a_given_input_is_explained_as_before(trained):
    p = Predictor.load(trained[0])
    full = replace(BARE, duration_s=600, language="en", description="A video about things",
                   recent_video_views=[5000, 8000], recent_video_age_days=[3, 10])  # fmt: skip
    assert not_given(full) == set()
    assert explain(p, full).effects["given"].all()


def test_the_ocr_overlap_is_the_titles(trained, monkeypatch):
    p = Predictor.load(trained[0])
    if "thumbnail" not in p.features.transform(pd.DataFrame([BARE.to_row()])):
        return  # a model without thumbnails: nothing to split
    enc = p.features.image_encoder_
    real = enc.transform
    monkeypatch.setattr(enc, "reads_text", True, raising=False)  # as an OCR encoder
    monkeypatch.setattr(enc, "transform", lambda paths, titles=None: real(paths))
    assert OCR_TITLE_GROUP in set(explain(p, BARE).effects["group"])


def test_the_cli_says_not_given_and_average_inputs(trained):
    args = ["explain", "--title", "Weekly Update", "--subscribers", "100000", "--category", "20"]
    res = CliRunner().invoke(app, [*args, "--model", str(trained[0])])
    assert res.exit_code == 0, res.output
    assert "average inputs" in res.output and "not given" in res.output
