"""Round 110: title suggestions compare versions at one moment, keep the draft first on a tie,
and don't wrap filler, lists, hashtags or other languages in English templates."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from ytviews.predictor import Predictor, VideoInput
from ytviews.suggest import claude_variants, rule_based_variants


def _fake(median=lambda v: 100.0):
    p = object.__new__(Predictor)
    seen = []

    def predict(videos):
        seen.extend(videos)
        return [SimpleNamespace(low=1.0, median=median(v), high=2.0) for v in videos]

    p.predict = predict
    return p, seen


def test_versions_of_an_undated_video_share_one_now():
    p, seen = _fake()
    p.compare_titles(VideoInput(title="a"), ["a", "b", "c"])
    assert seen[0].as_of is not None and {v.as_of for v in seen} == {seen[0].as_of}


def test_ties_keep_the_order_given():
    titles = ["Draft"] + [f"Low {i}" for i in range(5)] + [f"Tie {i}" for i in range(14)]
    p, _ = _fake(lambda v: 50.0 if v.title.startswith("Low") else 100.0)
    ranked = p.compare_titles(VideoInput(title="Draft"), titles)
    # stable: the draft, then equal rewrites in the order given (quicksort shuffled them)
    assert list(ranked["title"][:15]) == ["Draft"] + titles[6:]


def test_filler_only_drafts_get_no_rewrites():
    assert rule_based_variants("(Official Video)") == []
    assert rule_based_variants("Ep. 5") == []


def test_templates_keep_the_topic_and_its_tags():
    assert "The Truth About .NET 8" in rule_based_variants(".NET 8 Tutorial")  # not "NET 8"
    tagged = rule_based_variants("Minecraft Speedrun #shorts")
    assert "I Tried Minecraft Speedrun for 30 Days #shorts" in tagged
    assert not any("#shorts for" in t for t in tagged)
    assert "I Tried Minecraft for 30 Days" in rule_based_variants("Minecraft - Ep 5 - Finale")
    assert "The Truth About THE BEST Pizza" in rule_based_variants("I made THE BEST Pizza")


def test_lists_and_series_are_not_wrapped_as_topics():
    for title in ("Top 10 Anime", "Day 1 of Learning Piano", "10 Tips for Beginners"):
        assert not any(t.startswith(("I Tried", "The Truth", "Is ")) for t in
                       rule_based_variants(title))  # fmt: skip


def test_other_languages_get_no_english_templates():
    out = rule_based_variants("Cómo hacer pan casero", "es")
    assert out and not any("Expect" in t or "Tried" in t for t in out)


def test_claude_is_told_the_language():
    pytest.importorskip("anthropic")
    sent = {}

    class Client:
        class beta:  # noqa: N801
            class messages:  # noqa: N801
                @staticmethod
                def create(**kw):
                    sent.update(kw)
                    raise TypeError("Could not resolve authentication method")

    claude_variants("Cómo hacer pan", client=Client(), language="es")
    assert "Language: es" in sent["messages"][0]["content"]


def test_suggest_passes_the_language(monkeypatch):
    from ytviews import suggest

    got = []

    def variants(title, language=None):
        got.append(language)
        return []

    monkeypatch.setattr(suggest, "rule_based_variants", variants)
    p, _ = _fake()
    suggest.suggest_titles(p, replace(VideoInput(title="Hola"), language="es"))
    assert got == ["es"]
