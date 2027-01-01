"""Round 134: the keep-better gate. With too few channels for an interval it goes by the
point estimate (a clearly worse candidate was promoted); a comparison that isn't like for
like decides nothing; a few videos the current model can't score are left out instead of
promoting the candidate untested."""

import json

import numpy as np
import pandas as pd

from ytviews.compare import Comparison, gate_candidate, should_promote
from ytviews.predictor import Predictor


def _cmp(mae_a, mae_b, ci=(np.nan, np.nan), n=400, **kw):
    return Comparison("current", "candidate", n, mae_a, mae_b, *ci, **kw)


def test_too_few_channels_goes_by_the_point_estimate():
    assert not should_promote(_cmp(0.40, 0.80))  # was promoted: no interval read as "not worse"
    assert should_promote(_cmp(0.40, 0.41))  # within the margin: the fresher model
    assert should_promote(_cmp(0.40, 0.30))
    assert should_promote(_cmp(0.40, 0.80, n=10))  # too few videos to say anything: as before


def test_an_unlike_comparison_decides_nothing():
    worse = _cmp(0.40, 0.50, ci=(0.05, 0.15), comparable=False)
    assert should_promote(worse)  # a channel split's candidate was always declined
    assert not should_promote(_cmp(0.40, 0.50, ci=(0.05, 0.15)))


def _future(df, p):
    shift = pd.Timestamp(p.meta["created_at"]) - df["published_at"].min() + pd.Timedelta(days=1)
    return df.assign(published_at=df["published_at"] + shift, fetched_at=df["fetched_at"] + shift)


def _candidate(tmp_path, held, pred, split="time"):
    cand = tmp_path / f"cand_{split}"
    cand.mkdir()
    pd.DataFrame({"video_id": held["video_id"], "fetched_at": held["fetched_at"],
                  "views": held["views"], "pred_median": pred}).to_csv(
        cand / "test_predictions.csv", index=False)  # fmt: skip
    (cand / "meta.json").write_text(json.dumps({"split": split}))
    return cand


def test_one_unscorable_video_does_not_void_the_comparison(trained, synthetic_df, tmp_path,
                                                           monkeypatch):  # fmt: skip
    p = Predictor.load(trained[0])
    df = _future(synthetic_df, p)
    held = df.sort_values("fetched_at").drop_duplicates("video_id", keep="last").head(200)
    cand = _candidate(tmp_path, held, 1e9)  # wildly worse
    real = p.predict_frame

    def one_nan(frame):
        out = np.array(real(frame), dtype=float)
        out[0] = np.nan
        return out

    monkeypatch.setattr(p, "predict_frame", one_nan)
    check = gate_candidate(p, cand, df)
    assert np.isfinite(check.mae_a) and "could not score" in check.note
    assert not should_promote(check)  # was promoted: the current MAE was NaN


def test_split_notes_say_what_is_wrong(trained, synthetic_df, tmp_path):
    p = Predictor.load(trained[0])
    df = _future(synthetic_df, p)
    held = df.sort_values("fetched_at").drop_duplicates("video_id", keep="last").head(100)
    check = gate_candidate(p, _candidate(tmp_path, held, 1000.0, split="channel"), df)
    assert not check.comparable and "channels it never saw" in check.note
