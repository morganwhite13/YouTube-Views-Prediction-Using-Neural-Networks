"""Round 157: collection. Quota running out part-way through a channel keeps its videos
fetched so far; one batch the API refuses doesn't stop every later refresh at the same
place; a rate limit on trending charts stops the run instead of skipping every next chart;
the scheduled job saves what a run fetched before it stopped."""

from pathlib import Path

import pytest
import yaml

from ytviews.collect import collect_channels, collect_trending, refresh
from ytviews.store import VideoStore
from ytviews.youtube import QuotaExceeded


class HttpError(Exception):
    def __init__(self, status, content=b""):
        super().__init__(f"HTTP {status}")
        self.resp = type("R", (), {"status": status, "get": lambda self, k: None})()
        self.content = content


def _video(vid, ch="UC1"):
    return {"video_id": vid, "channel_id": ch, "channel_title": "c", "title": f"t {vid}",
            "description": "", "tags": "", "category_id": "20",
            "published_at": "2026-12-01T00:00:00+00:00", "duration_s": 600.0,
            "definition": "hd", "caption": 0, "views": 100, "likes": 1, "comments": 0,
            "fetched_at": "2026-12-30T00:00:00+00:00"}  # fmt: skip


class Fake:
    quota_used = 0

    def __init__(self, fail_videos_call=None, fail=None, trending_fail=None):
        self.calls, self.fail_videos_call, self.fail = 0, fail_videos_call, fail
        self.trending_fail = trending_fail or {}

    def channels(self, ids):
        return [{"channel_id": c, "channel_title": "c", "uploads_playlist": f"UU{c}",
                 "subscribers": 1000, "fetched_at": "2026-12-30T00:00:00+00:00"}
                for c in ids]  # fmt: skip

    def upload_ids(self, playlist, n):
        return [f"v{i:03d}" for i in range(n)]

    def videos(self, ids):
        self.calls += 1
        if self.calls == self.fail_videos_call:
            raise self.fail
        return [_video(i) for i in ids]

    def trending(self, region, category_id=None, max_videos=50):
        if region in self.trending_fail:
            raise self.trending_fail[region]
        return [_video(f"{region}{i}", ch=f"UC{region}") for i in range(3)]


def test_quota_running_out_part_way_through_a_channel_keeps_what_was_fetched(tmp_path):
    with VideoStore(tmp_path / "s.db") as store:
        client = Fake(fail_videos_call=3, fail=QuotaExceeded("out"))
        with pytest.raises(QuotaExceeded):
            collect_channels(client, store, ["UC1"], max_videos_per_channel=200)
        assert len(store.video_ids()) == 100  # two calls' worth, paid for; was 0
        assert "UC1" not in store.uploads_collected_at()  # not done: collected again next time


def test_a_refused_refresh_batch_goes_to_the_back(tmp_path):
    with VideoStore(tmp_path / "s.db") as store:
        store.upsert_videos([_video(f"v{i:03d}") for i in range(120)], source="test")
        client = Fake(fail_videos_call=1, fail=HttpError(400))  # e.g. a malformed stored id
        n = refresh(client, store, include_channels=False)
        assert n == 70  # the other batches still refreshed; was: the run stopped at once
        first_next_time = store.video_ids_stalest_first()[:50]
        assert "v000" not in first_next_time  # not first in line again


def test_a_rate_limit_on_refresh_still_stops_the_run(tmp_path):
    with VideoStore(tmp_path / "s.db") as store:
        store.upsert_videos([_video(f"v{i:03d}") for i in range(60)], source="test")
        client = Fake(fail_videos_call=1, fail=HttpError(429))
        with pytest.raises(HttpError):
            refresh(client, store, include_channels=False)


def test_a_rate_limit_on_trending_stops_instead_of_skipping_every_chart(tmp_path):
    limited = HttpError(403, b'{"reason": "rateLimitExceeded"}')
    with VideoStore(tmp_path / "s.db") as store:
        client = Fake(trending_fail={"GB": limited, "IN": limited})
        with pytest.raises(HttpError):  # was: GB and IN "skipped", a normal success
            collect_trending(client, store, regions=["US", "GB", "IN"],
                             max_videos_per_channel=0)  # fmt: skip


def test_the_scheduled_job_saves_what_a_failed_run_fetched():
    wf = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "collect.yml"
    steps = yaml.safe_load(wf.read_text())["jobs"]["collect"]["steps"]
    save = next(s for s in steps if s.get("name", "").startswith("Save the dataset"))
    collect = next(s for s in steps if s.get("name") == "Collect")
    cond = save["if"]
    assert "always()" in cond and f"steps.{collect['id']}.outcome == 'failure'" in cond
