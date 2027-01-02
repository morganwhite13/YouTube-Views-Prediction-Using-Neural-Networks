"""Round 100: prediction-time channel inputs match training's for videos already out, and for
ones published "now"."""

import os
import shutil
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from ytviews.predictor import Predictor, VideoInput

NOW = datetime(2030, 6, 1, 12, tzinfo=timezone.utc)
OUT = NOW - timedelta(days=5)  # a video already out


def _row(**kw):
    return VideoInput(title="x", as_of=NOW, **kw).to_row()


def test_ages_without_views_dont_crash_and_still_correct_the_count():
    row = _row(published_at=OUT, channel_video_count=10, channel_total_views=1e5,
               recent_video_age_days=[3.0, 9.0])  # fmt: skip
    assert row["channel_video_count"] == 9  # the upload 3 days ago came after it; was IndexError


def test_the_count_is_corrected_without_a_total():
    row = _row(published_at=OUT, channel_video_count=200,
               recent_video_views=[1e3] * 3, recent_video_age_days=[1.0, 2.0, 9.0])  # fmt: skip
    assert row["channel_video_count"] == 198  # was 200: two uploads came after it


def test_the_count_stays_at_least_one():
    row = _row(published_at=OUT, channel_video_count=3,
               recent_video_views=[1e3] * 5, recent_video_age_days=[0.5, 1, 2, 3, 4])  # fmt: skip
    assert row["channel_video_count"] == 1  # was -2 (log of it: NaN, not flagged missing)


def test_a_total_that_doesnt_fit_is_unknown_not_zero():
    row = _row(published_at=OUT, channel_video_count=10, channel_total_views=5e4,
               recent_video_views=[6e4], recent_video_age_days=[1.0])  # fmt: skip
    assert np.isnan(row["channel_avg_views"])  # was 0.0: "the other videos get no views"


def test_published_a_moment_ago_counts_as_now():
    just = NOW - timedelta(seconds=2)  # "publish now", stamped before it got here
    row = _row(published_at=just, channel_video_count=10,
               recent_video_views=[5e3, 4e3], recent_video_age_days=[20 / 1440, 3.0])  # fmt: skip
    assert row["channel_video_count"] == 11  # was 10: treated as already out
    # the upload 20 minutes before it is its twin, as in training (round 165): not history,
    # and the gap is from the one 3 days ago
    assert row["hist_count"] == 1
    assert row["gap_days"] == pytest.approx(3.0, abs=1e-3)


def test_views_without_ages_for_a_video_already_out_get_a_note():
    v = VideoInput(title="x", as_of=NOW, published_at=OUT, recent_video_views=[2e6, 5e3])
    assert any("without their ages" in n for n in v.input_notes())
    planned = VideoInput(title="x", as_of=NOW, published_at=NOW + timedelta(days=1),
                         recent_video_views=[2e6, 5e3])  # fmt: skip
    assert planned.input_notes() == ()


def test_a_save_stopped_part_way_leaves_no_stale_export(trained, tmp_path, monkeypatch):
    model = tmp_path / "m"
    shutil.copytree(trained[0], model)
    (model / "network.onnx").write_bytes(b"an export of the old network")
    p = Predictor.load(model)

    def killed(*a, **k):
        raise OSError("killed")

    monkeypatch.setattr(os, "replace", killed)
    with pytest.raises(OSError):
        p.save(model)
    assert not (model / "network.onnx").exists()  # was kept, to load with new files later
