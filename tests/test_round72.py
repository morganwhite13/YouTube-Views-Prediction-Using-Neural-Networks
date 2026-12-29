"""Round 72: fine-tuning the title encoder skips rows whose target is hidden."""

import numpy as np
from test_finetune import _fake  # noqa: E402

from ytviews import text


def test_fine_tuning_ignores_hidden_targets(monkeypatch):
    _fake(monkeypatch)
    titles = [("WOW!!! " if i % 2 else "a quiet update ") + str(i) for i in range(120)]
    y = np.array([2.0 if "!" in t else -2.0 for t in titles])
    y[::3] = np.nan  # hidden like counts
    enc = text.FineTunedSentenceEncoder("tiny", epochs=4, lr=0.05).fit(titles, y)
    assert np.isfinite(enc.history).all()  # NaN targets used to make every loss NaN
    assert enc.history[-1] < enc.history[0]
    text._MODEL_CACHE.clear()
