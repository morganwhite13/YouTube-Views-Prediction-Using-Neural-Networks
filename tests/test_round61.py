"""Round 61: drafts file encodings and names, typed view counts, splits on awkward data."""

import json

import numpy as np
import pandas as pd

from ytviews import drafts
from ytviews.drafts import load_drafts, parse_view_counts, save_draft
from ytviews.evaluate import split_frame


def test_view_counts_with_separators_in_a_comma_list():
    assert parse_view_counts("12,345, 6,789") == ([12345.0, 6789.0], [])
    assert parse_view_counts("1,00,000 2,50,000")[0] == [100000.0, 250000.0]  # lakh grouping
    assert parse_view_counts("10,20,30")[0] == [10.0, 20.0, 30.0]  # still a list


def test_drafts_file_with_a_byte_order_mark_is_read(tmp_path):
    p = tmp_path / "drafts.json"
    p.write_bytes(b"\xef\xbb\xbf" + json.dumps({"A": {"title": "A"}}).encode())
    assert "A" in load_drafts(p)
    save_draft("B", {"title": "B"}, path=p)
    assert set(load_drafts(p)) == {"A", "B"}  # not moved aside as corrupt


def test_utf8_file_with_one_bad_byte_is_not_decoded_as_the_locale(monkeypatch):
    monkeypatch.setattr(drafts.locale, "getencoding", lambda: "cp1252", raising=False)
    monkeypatch.setattr(drafts.locale, "getpreferredencoding", lambda _=False: "cp1252")
    raw = json.dumps({"Café": {}}, ensure_ascii=False).encode() + b"\x92"
    try:
        text = drafts._decode(raw)
    except UnicodeDecodeError:
        return
    raise AssertionError(f"decoded as cp1252: {text!r}")


def test_old_locale_file_uses_the_ansi_code_page_in_utf8_mode(monkeypatch):
    monkeypatch.setattr(drafts.locale, "getpreferredencoding", lambda _=False: "utf-8")
    monkeypatch.setattr(drafts.locale, "getencoding", lambda: "cp1252", raising=False)
    assert drafts._decode('{"Caf\xe9": {}}'.encode("cp1252")) == '{"Café": {}}'


def test_long_titles_sharing_a_prefix_get_separate_drafts(tmp_path):
    p = tmp_path / "drafts.json"
    base = "Minecraft Hardcore 100 Days Survival Challenge - Building The Ultimate Mega Base Part"
    n1 = save_draft("", {"title": base + " 1"}, path=p)
    n2 = save_draft("", {"title": base + " 2"}, path=p)
    assert n1 != n2 and len(n2) <= drafts.MAX_NAME
    assert save_draft("", {"title": base + " 1"}, path=p) == n1  # same title: overwrites
    assert len(load_drafts(p)) == 2


def test_time_split_with_tied_publish_dates_still_has_a_test_set():
    days = ["2024-05-01"] * 7 + ["2024-06-01"] * 3  # the 80% quantile falls on June 1
    df = pd.DataFrame({"video_id": [f"v{i}" for i in range(10)], "channel_id": "c",
                       "published_at": pd.to_datetime(days * 1)})  # fmt: skip
    df = pd.concat([df, df.assign(video_id=[f"w{i}" for i in range(10)])], ignore_index=True)
    tr, te = split_frame(df, "time", 0.2)
    assert len(te) == 4 and len(tr) == 16


def test_channel_split_with_one_channel_leaves_an_empty_test_side():
    df = pd.DataFrame({"video_id": list("abcd"), "channel_id": "c",
                       "published_at": pd.Timestamp("2024-01-01")})  # fmt: skip
    tr, te = split_frame(df, "channel", 0.2)
    assert len(tr) == 4 and len(te) == 0 and np.issubdtype(te.dtype, np.integer)
