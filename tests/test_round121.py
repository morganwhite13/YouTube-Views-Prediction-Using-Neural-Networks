"""Round 121: a comparison over fewer than MIN_CHANNELS channels gives no interval (missing
and empty channel ids are one group); the gate notes a candidate trained without a time split."""

import json

import numpy as np

from ytviews.compare import MIN_VIDEOS, _split_of, paired_comparison, should_promote


def _pair(n=60, worse=0.001):
    rng = np.random.default_rng(0)
    y = rng.normal(8, 1, n)
    a = y + rng.normal(0, 0.5, n)
    return y, a, a + np.sign(a - y) * worse  # B is a hair worse on every video


def test_missing_and_empty_channel_ids_are_one_group():
    y, a, b = _pair()
    groups = np.array(["", np.nan] * 30, dtype=object)
    out = paired_comparison(y, a, b, groups=groups)
    assert not np.isfinite(out.ci_low)  # was a one-point interval: "A is better"
    assert should_promote(out) and "channels" in out.verdict


def test_one_channel_gives_no_interval():
    y, a, b = _pair()
    out = paired_comparison(y, a, b, groups=np.array(["ch"] * len(y)))
    assert out.n >= MIN_VIDEOS and not np.isfinite(out.ci_low)  # was video resampling
    assert should_promote(out)


def test_many_channels_still_give_an_interval():
    y, a, b = _pair(worse=1.0)
    out = paired_comparison(y, a, b, groups=np.arange(len(y)) % 12)
    assert out.ci_low > 0 and not should_promote(out)


def test_the_candidates_split_is_read(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({"split": "random"}))
    assert _split_of(tmp_path) == "random" and _split_of(tmp_path / "none") is None
