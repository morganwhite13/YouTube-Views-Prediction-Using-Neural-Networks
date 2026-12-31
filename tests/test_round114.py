"""Round 114: a refresh doesn't spend every run on videos the API no longer returns; one run
stores one snapshot per video; channel stats already paid for survive quota running out."""

import pytest

from ytviews.collect import collect_channels, refresh
from ytviews.store import VideoStore
from ytviews.youtube import QuotaExceeded, YouTubeClient


def _rec(vid, at, views=100):
    return {"video_id": vid, "channel_id": "UC1", "title": vid, "fetched_at": at,
            "published_at": "2020-01-01T00:00:00Z", "views": views}  # fmt: skip


def test_videos_the_api_no_longer_returns_go_to_the_back(tmp_path):
    with VideoStore(tmp_path / "d.db") as store:
        store.upsert_videos([_rec("gone", "2020-01-02T00:00:00Z"),
                             _rec("live", "2020-01-03T00:00:00Z")])  # fmt: skip
        assert store.video_ids_stalest_first() == ["gone", "live"]

        class Client:
            def videos(self, ids):  # "gone" was deleted: nothing comes back for it
                return [_rec(v, "2020-01-04T00:00:00Z") for v in ids if v != "gone"]

            def channels(self, ids):
                return []

        refresh(Client(), store, include_channels=False)
        assert store.video_ids_stalest_first() == ["live", "gone"]  # was "gone" first forever


def test_one_run_stores_one_snapshot_per_video(tmp_path):
    with VideoStore(tmp_path / "d.db") as store:
        store.upsert_videos([_rec("v", "2020-01-02T00:00:00Z")])  # chart 1
        store.upsert_videos([_rec("v", "2020-01-02T00:03:00Z", 120)])  # chart 2, minutes later
        store.upsert_videos([_rec("v", "2020-01-03T00:00:00Z", 500)])  # the next day
        assert store.counts()["snapshots"] == 2  # was 3: the video counted twice in training


def test_channel_stats_paid_for_are_kept_when_quota_runs_out(fake_youtube, tmp_path):
    client = YouTubeClient(service=fake_youtube)
    real, calls = client.channels, []

    def channels(ids):
        calls.append(ids)
        if len(calls) > 1:
            raise QuotaExceeded("quota used up")
        return real(ids)

    client.channels = channels
    with VideoStore(tmp_path / "d.db") as store:
        with pytest.raises(QuotaExceeded):
            collect_channels(client, store, ["UC1"] + [f"UCx{i}" for i in range(60)])
        assert store.counts()["channels"] >= 1  # the first 50 were stored, not dropped
