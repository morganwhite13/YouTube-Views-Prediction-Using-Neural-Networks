"""Round 81: title variants keep the draft's meaning; an unreadable drafts file is explained."""

import pytest

from ytviews.suggest import rule_based_variants


def test_a_blank_draft_gets_no_variants():
    assert rule_based_variants(" ") == []  # was " (I Didn't Expect This)" and the like


def test_a_removed_episode_marker_leaves_one_separator():
    out = rule_based_variants("Minecraft | Episode 5 | Finale")
    assert out and not any("| |" in t for t in out)


def test_a_question_mark_and_a_minus_sign_are_kept():
    assert all("-40 Degrees" in t for t in rule_based_variants("-40 Degrees Challenge"))
    assert all("?" in t for t in rule_based_variants("Is It Worth It?"))


@pytest.mark.parametrize("title", ["40 Degrees Challenge", "Minecraft Hacks"])
def test_templates_do_not_repeat_the_topics_last_word(title):
    last = title.split()[-1]
    assert not any(f"{last} {last}" in t for t in rule_based_variants(title))


def test_daily_inside_a_topic_is_kept():
    out = rule_based_variants("I Tested Cheap Daily Vitamins")
    assert "The Truth About Cheap Daily Vitamins" in out  # was "The Truth About Cheap"
    assert "The Truth About Pasta" in rule_based_variants("I Cooked Pasta Every Day")


def test_an_undecodable_drafts_file_is_a_clear_error_and_is_kept(tmp_path):
    from ytviews.drafts import DraftsUnreadable, load_drafts, save_draft

    path = tmp_path / "drafts.json"
    path.write_bytes(b'{"a": {"title": "caf\\u00e9"}, "b": "\\xff\xff"}')
    assert load_drafts(path) == {}
    with pytest.raises(DraftsUnreadable, match="aren't valid text"):
        save_draft("x", {"title": "x"}, path=path)
    assert path.read_bytes().endswith(b'\xff"}')  # not replaced
