"""Round 124: the drift monitor doesn't call for a retrain from a tiny reference, a
NaN among too few videos, a reference from a random/channel split, or channels collected
after training; and a retrain the gate kept out is recorded in the kept model's meta.json."""

import json

import numpy as np
import pandas as pd

from ytviews.monitor import MonitorResult, monitor
from ytviews.predictor import Predictor

WEEKLY = pd.DataFrame(columns=["week", "n", "mae_log"])
SINCE = pd.Timestamp("2030-01-01", tz="UTC")


def _verdict(n=100, live=0.5, ref=0.5, ref_n=None, split="time"):
    reference = {"mae_log": ref} | ({"n_videos": ref_n} if ref_n is not None else {})
    return MonitorResult(SINCE, n, {"mae_log": live}, reference, WEEKLY, split=split).verdict


def test_a_broken_reference_says_so():
    v = _verdict(ref=np.nan)  # a diverged model: still a retrain (round 68), named as such
    assert v.startswith("degraded") and "training-time error is not a number" in v


def test_a_nan_among_few_videos_is_too_few():
    assert _verdict(n=3, live=np.nan).startswith("too few")  # was "degraded"
    assert _verdict(n=100, live=np.nan).startswith("degraded")  # still, with enough


def test_a_tiny_reference_is_not_judged_by():
    assert not _verdict(live=0.8, ref=0.4, ref_n=8).startswith("degraded")
    assert _verdict(live=0.8, ref=0.4, ref_n=200).startswith("degraded")


def test_a_random_split_reference_is_not_like_for_like():
    assert _verdict(live=0.8, ref=0.4, split="random").startswith("unclear")


def test_channels_collected_after_training_are_not_scored(trained, synthetic_df):
    p = Predictor.load(trained[0])
    p.meta["created_at"] = "2000-01-01T00:00:00+00:00"  # before any video was fetched
    result = monitor(p, synthetic_df, since="2000-01-01")
    assert result.n_videos == 0  # was every video, all from channels it never had
    assert result.new_channel_videos == synthetic_df["video_id"].nunique()


def test_a_declined_retrain_is_remembered(tmp_path):
    from ytviews.cli import _note_declined

    (tmp_path / "meta.json").write_text(json.dumps({"created_at": "2030-01-01"}))
    _note_declined(tmp_path, 42)
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["retrain_declined"]["new_videos"] == 42 and meta["created_at"] == "2030-01-01"
