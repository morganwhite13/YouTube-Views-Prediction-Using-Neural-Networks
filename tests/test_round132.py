"""Round 132: title suggestions. Over-long or refused titles (Claude's, the user's) are left
out; near-copies are one title; drafts in other scripts get no English templates; more
separators, hashtags, Spanish "¡...!", sequel numbers and qualifiers in brackets are kept
right; an SDK too old for the request falls back to the rules."""

from types import SimpleNamespace

import pytest

from ytviews.predictor import Predictor, VideoInput
from ytviews.suggest import claude_variants, rule_based_variants, suggest_titles

VIDEO = VideoInput(title="Minecraft Hardcore!", subscribers=100_000, category_id="20")


def test_titles_youtube_refuses_are_left_out(trained):
    p = Predictor.load(trained[0])
    ranked = suggest_titles(p, VIDEO, extra=["x" * 150, "A <b>bold</b> title", "Fine Title"])
    titles = set(ranked["title"])
    assert "Fine Title" in titles and VIDEO.title in titles
    assert not any(len(t) > 100 or "<" in t for t in titles)  # were ranked and recommendable


def test_near_copies_are_one_title(trained):
    p = Predictor.load(trained[0])
    extra = [" Minecraft Hardcore! ", "Minecraft  Hardcore", "   ", "Cafe\u0301 Hardcore",
             "Caf\u00e9 Hardcore"]  # fmt: skip
    ranked = suggest_titles(p, VIDEO, extra=extra)
    titles = list(ranked["title"])
    assert [t for t in titles if " ".join(t.split()).rstrip("!") == "Minecraft Hardcore"] == [
        VIDEO.title
    ]  # was three rows, one of them "the best title"
    import unicodedata

    assert len({unicodedata.normalize("NFC", t) for t in titles}) == len(titles)
    assert "" not in titles and "   " not in titles


def test_a_draft_in_another_script_gets_no_english_templates():
    out = rule_based_variants("マインクラフト 100日 サバイバル")
    assert not any("I Tried" in t or "Worth It" in t or "Expect" in t for t in out)


@pytest.mark.parametrize("sep", ["—", "•", "/"])
def test_other_separators(sep):
    out = rule_based_variants(f"Minecraft {sep} Ep 5 {sep} Finale")
    assert not any(f"{sep} {sep}" in t or f"{sep}  {sep}" in t for t in out)  # was "— —"


def test_hashtags_are_not_a_topic():
    assert rule_based_variants("#minecraft #shorts") == []
    out = rule_based_variants("#minecraft Hardcore Survival")
    assert not any("About #minecraft" in t or "Tried #minecraft" in t for t in out)


def test_a_spanish_exclamation_keeps_its_close():
    out = rule_based_variants("Minecraft Hardcore ¡Increíble!", language="es")
    assert all(t.count("¡") == t.count("!") for t in out)  # was "¡Increíble" unclosed


def test_sequels_and_qualifiers_are_kept():
    assert not any(t in ("Is Dune Actually Worth It?", "The Truth About Dune", "Dune Review")
                   for t in rule_based_variants("Dune Part 2 Review"))  # fmt: skip
    assert any("(Vegan)" in t for t in rule_based_variants("Cooking (Vegan) Lasagna"))
    assert "Minecraft Hardcore" in rule_based_variants("Minecraft Hardcore (Official Video)")


def test_an_sdk_too_old_falls_back(monkeypatch):
    class Old:
        beta = SimpleNamespace(messages=SimpleNamespace(create=_old_create))

    anthropic = pytest.importorskip("anthropic")
    monkeypatch.setattr(anthropic, "__version__", "0.40.0")  # from another project
    assert claude_variants("Minecraft", client=Old()) == []  # was raised: a 500 from /plan


def _old_create(**kwargs):
    raise TypeError("create() got an unexpected keyword argument 'fallbacks'")
