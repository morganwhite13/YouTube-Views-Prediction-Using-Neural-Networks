"""Property-based tests: random but valid inputs must never crash or give nonsense."""

from __future__ import annotations

import dataclasses
import math
import os
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo, available_timezones

import numpy as np
import pytest

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import HealthCheck, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from ytviews.intervals import widen  # noqa: E402
from ytviews.predictor import Predictor, VideoInput  # noqa: E402

# More examples locally with YTVIEWS_PROPERTY_EXAMPLES=500 (CI keeps it quick).
EXAMPLES = int(os.environ.get("YTVIEWS_PROPERTY_EXAMPLES", "40"))
SETTINGS = settings(
    max_examples=EXAMPLES, deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)  # fmt: skip
text = st.text(st.characters(codec="utf-8", exclude_categories=("Cs",)), max_size=300)
counts = st.one_of(st.none(), st.floats(0, 1e10, allow_nan=False))
moments = st.datetimes(
    min_value=datetime(2005, 4, 24), max_value=datetime(2099, 12, 31),
    timezones=st.one_of(st.none(), st.just(timezone.utc),
                        st.sampled_from(["Asia/Tokyo", "America/St_Johns", "Asia/Kathmandu",
                                         "Pacific/Chatham", "Europe/London"]).map(ZoneInfo)),
)  # fmt: skip
videos = st.builds(
    VideoInput,
    title=text,
    subscribers=counts,
    description=text,
    tags=st.lists(st.text(max_size=30), max_size=20),
    category_id=st.sampled_from(["1", "10", "20", "22", "24", "27", "28", "999", ""]),
    duration_s=st.one_of(st.none(), st.floats(0, 12 * 3600, allow_nan=False)),
    published_at=st.one_of(st.none(), moments),
    age_days=st.floats(1 / 24, 3650, allow_nan=False),
    channel_video_count=counts,
    channel_total_views=counts,
    recent_video_views=st.lists(st.floats(0, 1e9, allow_nan=False), max_size=10),
    caption=st.booleans(),
    hd=st.booleans(),
    language=st.one_of(st.none(), st.sampled_from(["en", "es-419", "ja", "xx", ""])),
    is_short=st.one_of(st.none(), st.booleans()),
)


@pytest.fixture(scope="module")
def predictor(trained):
    return Predictor.load(trained[0])


@SETTINGS
@given(video=videos)
def test_any_valid_video_gets_an_ordered_finite_range(predictor, video):
    (p,) = predictor.predict(video)
    assert all(math.isfinite(v) and v >= 0 for v in (p.low, p.median, p.high))
    assert p.low <= p.median * (1 + 1e-6) and p.median <= p.high * (1 + 1e-6)


@SETTINGS
@given(video=videos, ages=st.lists(st.floats(1 / 24, 3650), min_size=2, max_size=6))
def test_predicted_views_never_fall_as_a_video_ages(predictor, video, ages):
    ages = sorted(ages)
    medians = [p.median for p in predictor.predict([
        VideoInput(**{**video.__dict__, "age_days": a}) for a in ages
    ])]  # fmt: skip
    assert all(b >= a * (1 - 1e-4) - 1e-6 for a, b in zip(medians, medians[1:], strict=False))


@SETTINGS
@given(video=videos)
def test_video_json_round_trips(video):
    back = VideoInput.from_json(video.to_json())
    # same instant: a local time in a DST gap (03:00 the night clocks jump) compares unequal
    # to that instant in any other zone (PEP 495), though the offset kept is the right one
    if video.published_at is not None:
        assert back.published_at.timestamp() == video.published_at.timestamp()
        back = dataclasses.replace(back, published_at=video.published_at)
    assert back == video


@settings(max_examples=max(EXAMPLES // 3, 5), deadline=None,
          suppress_health_check=[HealthCheck.function_scoped_fixture])  # fmt: skip
@given(
    name=st.sampled_from(sorted(available_timezones())),
    start=st.datetimes(min_value=datetime(2020, 1, 1), max_value=datetime(2040, 1, 1)),
)
def test_publish_times_work_in_every_timezone(predictor, name, start):
    grid = predictor.publish_times(VideoInput(title="x"), name, start.replace(tzinfo=timezone.utc))
    assert 7 * 24 - 2 <= len(grid) <= 7 * 24  # a skipped DST hour (or two) is left out
    assert not grid.duplicated(["weekday_index", "hour"]).any()
    assert grid["median"].gt(0).all() and grid["vs_best"].max() == 1.0
    times = grid["published_at"].sort_values()
    assert times.iloc[-1] - times.iloc[0] <= timedelta(days=7)


scalars = (
    st.none()
    | st.booleans()
    | st.floats(allow_nan=False, allow_infinity=False)
    | st.integers()
    | st.text(max_size=50)
)
json_values = st.recursive(
    scalars,
    lambda inner: (
        st.lists(inner, max_size=5) | st.dictionaries(st.text(max_size=10), inner, max_size=5)
    ),
    max_leaves=20,
)
payloads = st.dictionaries(
    st.sampled_from(["title", "subscribers", "tags", "published_at", "duration_s", "age_days",
                     "recent_video_views", "category_id", "language", "is_short", "extra"]),
    json_values, max_size=8,
)  # fmt: skip


@SETTINGS
@given(body=payloads)
def test_the_api_answers_any_json_without_a_server_error(trained, body):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from ytviews.api import create_app

    client = _client(trained[0], TestClient, create_app)
    r = client.post("/predict", json=body)
    assert r.status_code in (200, 422), (body, r.text)


_clients: dict = {}


def _client(path, test_client, create_app):
    if path not in _clients:
        _clients[path] = test_client(create_app(path))
    return _clients[path]


@SETTINGS
@given(
    video=videos,
    observed=st.floats(0, 1e9, allow_nan=False),
    age=st.floats(1 / 24, 400, allow_nan=False),
)
def test_live_forecasts_are_ordered_and_never_below_what_is_seen(predictor, video, observed, age):
    published = video.published_at
    if published is not None:
        published = published if published.tzinfo else published.replace(tzinfo=timezone.utc)
        if published >= video._now():  # views on a video not out yet: refused, not scored
            with pytest.raises(ValueError, match="not in the past"):
                predictor.track(video, observed, age)
            return
        if published + timedelta(days=age) > video._now() + timedelta(hours=1):
            # views older than the video (round 130): refused too. Which examples these are
            # depends on today's date, so they are checked here rather than drawn around.
            with pytest.raises(ValueError, match="older than the video"):
                predictor.track(video, observed, age)
            return
    nc = predictor.track(video, observed, age)
    f = nc.forecast
    assert (f["days"] > age).all() or len(f) == 1
    for col in ("low", "median", "high"):
        assert f[col].map(math.isfinite).all() and (f[col] >= observed).all()
        assert f[col].is_monotonic_increasing
    assert (f["low"] <= f["median"] * (1 + 1e-9)).all()
    assert (f["median"] <= f["high"] * (1 + 1e-9)).all()


@settings(max_examples=max(EXAMPLES // 4, 5), deadline=None,
          suppress_health_check=[HealthCheck.function_scoped_fixture])  # fmt: skip
@given(video=videos)
def test_explanations_add_up_to_the_prediction(predictor, video):
    ex = predictor.explain(video)
    total = math.log1p(ex.predicted_views) - math.log1p(ex.baseline_views)
    assert math.isclose(float(ex.effects["log_effect"].sum()), total, abs_tol=1e-6)


@settings(max_examples=max(EXAMPLES // 8, 3), deadline=None,
          suppress_health_check=[HealthCheck.function_scoped_fixture])  # fmt: skip
@given(
    n=st.integers(1, 4),
    min_gap=st.integers(1, 3),
    days=st.integers(1, 10),
    tz=st.sampled_from(["UTC", "America/New_York", "Asia/Kathmandu", "Australia/Lord_Howe"]),
)
def test_calendars_place_every_video_once_with_the_minimum_gap(predictor, n, min_gap, days, tz):
    from ytviews.planner import calendar

    vids = [VideoInput(title=f"Video {i}", subscribers=1000 * (i + 1)) for i in range(n)]
    plan = calendar(predictor, vids, timezone_name=tz, days=days, min_gap_days=min_gap,
                    start=datetime(2030, 3, 1, tzinfo=timezone.utc))  # fmt: skip
    assert sorted(plan["title"]) == sorted(v.title for v in vids)
    local = plan["published_at"].map(lambda t: t.date().toordinal()).to_numpy()
    assert (local[1:] - local[:-1] >= min_gap).all()
    assert plan["published_at"].is_monotonic_increasing


@given(
    st.lists(st.floats(-20, 20), min_size=3, max_size=7).map(sorted),
    st.floats(-10, 10),
    st.data(),
)
def test_widen_keeps_any_range_ordered_with_the_median_fixed(row, offset, data):
    m = data.draw(st.integers(1, len(row) - 2))  # the median is never an outer column
    q = np.array([row])
    out = widen(q.copy(), m, offset)
    assert (np.diff(out, axis=1) >= 0).all()
    assert out[0, m] == q[0, m]
    if offset >= 0:  # widening never narrows, and moves the outer two by exactly the offset
        assert np.isclose(out[0, 0], q[0, 0] - offset) and np.isclose(out[0, -1], q[0, -1] + offset)
