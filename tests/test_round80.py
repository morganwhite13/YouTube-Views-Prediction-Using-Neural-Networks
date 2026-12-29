"""Round 80: strict JSON from compare and monitor, a fair keep-better gate, in-sample notes."""

import json

import numpy as np
import pandas as pd

from ytviews.compare import compare_models, gate_candidate
from ytviews.competitors import compare_channels, to_markdown
from ytviews.monitor import MonitorResult, summary_dict
from ytviews.predictor import Predictor


def _future(df, p):
    shift = pd.Timestamp(p.meta["created_at"]) - df["published_at"].min() + pd.Timedelta(days=1)
    return df.assign(published_at=df["published_at"] + shift, fetched_at=df["fetched_at"] + shift)


def test_json_output_has_no_bare_nan(trained, synthetic_df):
    p = Predictor.load(trained[0])
    empty = compare_models(p, p, synthetic_df)  # nothing unseen: n=0, every number NaN
    assert empty.n == 0
    json.dumps(empty.as_dict(), allow_nan=False)  # raised: NaN isn't JSON
    few = MonitorResult(pd.Timestamp("2026-01-01", tz="UTC"), 2,
                        {"mae_log": 0.5, "spearman": np.nan}, {"mae_log": 0.4},
                        pd.DataFrame(columns=["week", "n", "mae_log"]))  # fmt: skip
    out = summary_dict(few)
    json.dumps(out, allow_nan=False)
    assert out["live"]["spearman"] is None


def test_the_gate_clips_the_candidates_saved_predictions_like_the_current_models(
    trained, synthetic_df, tmp_path
):
    p = Predictor.load(trained[0])
    df = _future(synthetic_df, p)
    held = df.sample(frac=0.3, random_state=0)
    maes = []
    for value in (0.0, -0.33):  # a log median below 0 is saved as a negative view count
        cand = tmp_path / f"c{value}"
        cand.mkdir()
        pd.DataFrame({"video_id": held["video_id"], "fetched_at": held["fetched_at"],
                      "views": held["views"], "pred_median": value}).to_csv(
            cand / "test_predictions.csv", index=False)  # fmt: skip
        maes.append(gate_candidate(p, cand, df).mae_b)
    assert maes[0] == maes[1]  # both are 0 views once clipped, as predictions always are


def test_a_split_only_model_is_still_in_sample_for_videos_it_saw(trained, synthetic_df):
    p = Predictor.load(trained[0])
    latest = synthetic_df.sort_values("fetched_at").drop_duplicates("video_id", keep="last")
    ids = latest["channel_id"].value_counts().index[:2].tolist()
    p.meta["trained_on"] = "train split"  # --no-refit, after these videos were collected
    result = compare_channels(p, synthetic_df, ids)
    assert result.in_sample and "may have been trained on these videos" in to_markdown(result)
    later = _future(synthetic_df, p)  # collected after training: out of sample
    assert not compare_channels(p, later, ids).in_sample
