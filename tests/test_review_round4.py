"""Fixes from a review of suggest, drafts, analysis and benchmark."""

import json

import pandas as pd
import pytest

from ytviews.analysis import videos_from_frame
from ytviews.drafts import MAX_NAME, load_drafts, save_draft
from ytviews.suggest import claude_variants, rule_based_variants


def test_a_corrupt_drafts_file_is_kept_aside_not_overwritten(tmp_path):
    path = tmp_path / "drafts.json"
    path.write_text('{"half a file": {"title": ')
    assert load_drafts(path) == {}  # the app still opens
    save_draft("New", {"title": "n"}, path)
    assert list(load_drafts(path)) == ["New"]
    (backup,) = tmp_path.glob("drafts.json.corrupt-*")
    assert backup.read_text().startswith('{"half')  # recoverable


def test_reading_a_corrupt_drafts_file_leaves_it_alone(tmp_path):
    path = tmp_path / "drafts.json"
    path.write_text("{oops")
    assert load_drafts(path) == {}
    assert path.read_text() == "{oops" and not list(tmp_path.glob("*.corrupt-*"))


def test_drafts_written_in_a_windows_encoding_still_load(tmp_path, monkeypatch):
    import locale

    monkeypatch.setattr(locale, "getpreferredencoding", lambda do_setlocale=True: "cp1252")
    monkeypatch.setattr(locale, "getencoding", lambda: "cp1252", raising=False)  # 3.11+
    path = tmp_path / "drafts.json"
    path.write_bytes('{"Café vlog": {"title": "x"}}'.encode("cp1252"))  # older ytviews on Windows
    assert list(load_drafts(path)) == ["Café vlog"]
    save_draft("Other", {"title": "o"}, path)
    assert set(json.loads(path.read_text(encoding="utf-8"))) == {"Café vlog", "Other"}


def test_drafts_are_utf8_whatever_the_locale(tmp_path):
    path = tmp_path / "drafts.json"
    save_draft("I Tried 🔥 Ramen", {"title": "I Tried 🔥 Ramen"}, path)
    assert "I Tried 🔥 Ramen" in json.loads(path.read_text(encoding="utf-8"))


def test_an_undecodable_drafts_file_stops_the_save_instead_of_being_garbled(tmp_path, monkeypatch):
    import locale

    monkeypatch.setattr(locale, "getpreferredencoding", lambda do_setlocale=True: "UTF-8")
    path = tmp_path / "drafts.json"
    raw = '{"I Tried 🔥 Ramen": {"title": "x"}}'.encode() + b"\xff"
    path.write_bytes(raw)
    from ytviews.drafts import DraftsUnreadable

    with pytest.raises(DraftsUnreadable):  # a clear error naming the file, which is kept
        save_draft("Other", {"title": "o"}, path)
    assert path.read_bytes() == raw


def test_a_plan_suffix_survives_a_long_title(tmp_path):
    path = tmp_path / "drafts.json"
    title = "x" * MAX_NAME
    mine = save_draft(title, {"title": "mine"}, path)
    plan = save_draft(title, {"title": "plan"}, path, suffix=" (plan)")
    assert plan.endswith(" (plan)") and len(plan) == MAX_NAME and plan != mine
    assert load_drafts(path)[mine]["title"] == "mine"  # not overwritten


def test_emphasis_capitalises_the_whole_word_not_a_substring():
    variants = rule_based_variants("iPhone Phones Review")
    assert "iPhone PHONES Review" in variants
    assert not any(v.startswith("iPHONE") for v in variants)


def test_claude_without_an_api_key_falls_back_quietly(monkeypatch):
    pytest.importorskip("anthropic")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    assert claude_variants("My video") == []  # the SDK raises TypeError on the request


def test_other_type_errors_from_the_sdk_are_not_hidden():
    anthropic = pytest.importorskip("anthropic")

    class Client:
        class beta:  # noqa: N801
            class messages:  # noqa: N801
                @staticmethod
                def create(**kw):
                    raise TypeError("create() got an unexpected keyword argument 'fallbacks'")

    with pytest.raises(TypeError, match="fallbacks"):
        claude_variants("My video", client=Client())
    assert anthropic  # imported for the skip only


def test_a_csv_row_without_a_title_is_named():
    df = pd.DataFrame({"title": ["Fine", None], "duration_s": [60, 60]})
    with pytest.raises(ValueError, match="row 3 has no title"):
        videos_from_frame(df)


def test_trending_channels_collected_recently_can_be_skipped(monkeypatch):
    from ytviews import collect

    seen = {}
    monkeypatch.setattr(collect, "collect_channels", lambda *a, **kw: seen.update(kw) or 0)
    client = type("C", (), {"trending": lambda self, **kw: [], "videos": lambda self, ids: []})()
    store = type("S", (), {"upsert_videos": lambda self, *a, **kw: 0})()
    collect.collect_trending(client, store, skip_fresh_days=1.0)
    assert seen["skip_fresh_days"] == 1.0


def test_current_subscribers_uses_the_newest_channel_snapshot_with_a_count():
    import numpy as np
    import pandas as pd

    from ytviews.channel_report import current_subscribers

    t = pd.Timestamp
    rows = pd.DataFrame({
        "fetched_at": [t(d, tz="UTC") for d in ("2026-01-01", "2026-01-02", "2026-02-01")],
        "channel_fetched_at": [t(d, tz="UTC") for d in ("2026-06-01", "2026-01-02", "2026-02-01")],
        "subscribers_at_fetch": [500_000.0, 300_000.0, np.nan],
        "subscribers": [1.0, 1.0, 1.0],
    })  # fmt: skip
    # the June channel snapshot is newest, though its video was fetched first; the latest
    # video row's snapshot hides the count
    assert current_subscribers(rows) == 500_000.0
