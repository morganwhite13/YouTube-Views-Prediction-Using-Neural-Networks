"""Round 165: features and text. A planned video's history leaves out an upload from the
hour before it, as training does; the fine-tuned title encoder encodes under the shared
lock."""

import numpy as np
import pytest

from ytviews.features import history_from_recent
from ytviews.predictor import VideoInput


def test_a_planned_video_leaves_out_an_upload_from_the_hour_before():
    h = history_from_recent([9e5, 1e3, 2e3], [0.02, 3.0, 7.0], wait_days=0.0)
    assert h["hist_count"] == 2.0  # was 3: the 30-minute-old upload counted
    v = VideoInput(title="t", recent_video_views=[9e5, 1e3], recent_video_age_days=[0.02, 3.0])
    assert v.to_row()["gap_days"] == pytest.approx(3.0, abs=0.01)  # was 0.02


def test_the_fine_tuned_encoder_encodes_under_the_lock(monkeypatch):
    pytest.importorskip("torch")
    from ytviews import text

    enc = text.FineTunedSentenceEncoder.__new__(text.FineTunedSentenceEncoder)
    monkeypatch.setattr(text.FineTunedSentenceEncoder, "output_dim", 4)
    held = []

    class Model:
        def encode(self, texts, **kw):
            held.append(text.ENCODE_LOCK._is_owned())
            return np.zeros((len(texts), 4))

    monkeypatch.setattr(enc, "_model", lambda: held.append(text.ENCODE_LOCK._is_owned())
                        or Model())  # fmt: skip
    enc.transform(["a title"])
    assert held == [True, True]  # was: built and encoded outside the lock
