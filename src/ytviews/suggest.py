"""Title suggestions: generate candidate titles, then let the view model rank them.

Candidates come from two places:

* **rules** - deterministic rewrites of your draft using common YouTube title patterns
  (curiosity gap, numbers, challenge framing, ...). Free and offline.
* **Claude** (optional, ``use_llm=True``) - asks Claude for fresh alternatives that keep the
  video's actual topic. Needs ``pip install ytviews[llm]`` and Anthropic credentials
  (e.g. ``ANTHROPIC_API_KEY``); each call is a paid API request.

The model only ranks what it is given. It can't tell whether a title is *honest* about the
video, so treat its ranking as one input, not a verdict.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import replace
from typing import TYPE_CHECKING

import pandas as pd

from .categories import CATEGORY_NAMES

if TYPE_CHECKING:  # pragma: no cover
    from .predictor import Predictor, VideoInput

log = logging.getLogger(__name__)

CLAUDE_MODEL = "claude-opus-5-5"

# Templates that take a topic ("Minecraft Hardcore"), and ones that can wrap any title,
# including a whole sentence ("I Survived 100 Days in Minecraft", "Why I Quit My Job").
_TOPIC_TEMPLATES = [
    "I Tried {core} for 30 Days",
    "The Truth About {core}",
    "Why {core} Changes Everything",
    "{core} - Everything You Need to Know",
    "I Spent $1,000 on {core}",
    "Is {core} Actually Worth It?",
    "{core} Challenge",
    "Testing Viral {core} Hacks",
    "Beginner vs Pro: {core}",
]
_CLAUSE_TEMPLATES = [
    "{core} (I Didn't Expect This)",
    "{core} - Here's What Happened",
]
# Separators between a title's parts: "A | B", "A - B", "A — B", "A • B", "A / B"
_SEP = r"|:\-–—•·/"
# Filler: an episode marker at the start, the end or between separators ("Minecraft - Ep 5 -
# Finale"), not a sequel inside the title ("Dune Part 2 Review"); and brackets holding known
# filler ("(Official Video)", "[4K]", "(2024)"), not a qualifier ("Cooking (Vegan) Lasagna").
_EPISODE = r"(?:episode|ep\.?|part|pt\.?)\s*\d+"
_FILLER_WORDS = (
    rf"official(?:\s+(?:music|lyric))?\s+(?:video|audio)|lyrics?(?:\s+video)?|4k|hd|uhd|"
    rf"full(?:\s+(?:video|movie|episode))?|\d{{4}}|{_EPISODE}|audio|live|remastered|shorts?|"
    rf"explicit"
)
_BRACKETS = re.compile(rf"\s*[(\[]\s*(?:{_FILLER_WORDS})\s*[)\]]", re.IGNORECASE)
_EPISODES = re.compile(
    rf"(?:^|(?<=[{_SEP}]))\s*{_EPISODE}\s*(?=[{_SEP}]|$)|\s+{_EPISODE}\s*$", re.IGNORECASE
)


def _strip_filler(title: str) -> str:
    """The title without filler brackets, then without episode markers (a marker that ended
    the title before a "(Full)" ends it after)."""
    return _EPISODES.sub("", _BRACKETS.sub("", title))


# A draft that is already a sentence or a question, not a topic.
_SENTENCE = re.compile(
    r"^(?:i|i'm|i've|we|we're|my|our|you|your|this|these|why|how|what|when|where|who|which|"
    r"is|are|can|should|does|do|did|will|would)\b",
    re.IGNORECASE,
)
# "I tried / built / spent ... X": X is a topic the topic templates can use.
_FIRST_PERSON = re.compile(
    r"^(?:i|we)\s+(?:tried|tested|played|built|made|bought|spent \S+ on|learned|cooked|"
    r"reviewed|ranked|attempted)\s+(?P<topic>.+)$",
    re.IGNORECASE,
)
# A draft that already has a format: "X vs Y" or "$1 vs ..." comparisons get no second
# format; a trailing format word ("iPhone 17 Review") is dropped to find the topic.
_COMPARISON = re.compile(r"\bvs\.?\b|\$\d", re.IGNORECASE)
_SEPARATORS = re.compile(rf"\s*([{_SEP}])(?:\s*[{_SEP}])+\s*")  # "A | | B": a removed middle
_FORMAT_SUFFIX = re.compile(
    r"\s+(?:review|tutorial|guide|explained|unboxing|tier list|ranked|reaction)$", re.IGNORECASE
)
# "Top 10 ...", "10 Tips ...", "Day 3 of ...": a list or a series, not a topic to wrap
_LISTING = re.compile(r"^(?:top\s+\d+|\d+\s+[a-z]+s\b|day\s+\d+\s+of)\b", re.IGNORECASE)
# trailing hashtags and emoji stay at the end of every variant, not inside a template
_TRAILING_TAGS = re.compile(r"(?:\s+(?:#\w+|[^\w\s$€£!?.,:;'\"()&+-]+))+$")
_SMALL_WORDS = {"a", "an", "and", "as", "at", "but", "by", "for", "in", "of", "on", "or", "the",
                "to", "vs", "with"}  # fmt: skip


def _core(title: str) -> str:
    core = _strip_filler(title)
    core = _SEPARATORS.sub(r" \1 ", core)  # "A | Episode 5 | B" -> "A | B"
    core = re.sub(rf"[{_SEP}]+\s*$", "", core)
    core = re.sub(r"\s+", " ", core)
    # a trailing "?" keeps a question a question, and a leading "-" before a number is a sign;
    # a "!" closing a Spanish "¡" stays, as a "?" does
    strip = " .|-–—•·/:" + ("" if "¡" in core else "!")
    core = re.sub(r"^(?:[\s!?|:–—•·/]|\.{2,}|\.(?=\s)|-(?!\d))+", "", core).rstrip(strip)
    return core or title.strip()


def _latin(text: str) -> bool:
    """Whether most of ``text``'s letters are Latin: the English templates can wrap it."""
    import unicodedata

    letters = [c for c in text if c.isalpha()]
    if not letters:
        return True
    latin = sum(unicodedata.name(c, "").startswith("LATIN") for c in letters)
    return latin >= len(letters) / 2


def _title_case(text: str) -> str:
    words = text.split()
    out = []
    for i, w in enumerate(words):
        if any(c.isupper() for c in w) or not w[:1].isalpha():
            out.append(w)  # keep acronyms, "iPhone", "$1,000", "#shorts"
        elif 0 < i < len(words) - 1 and w.lower() in _SMALL_WORDS:
            out.append(w.lower())
        else:
            out.append(w[:1].upper() + w[1:])
    return " ".join(out)


# lower or title case only: an all-caps "THE" is emphasis ("I made THE BEST pizza")
_ARTICLE = re.compile(r"^(?:[Tt]he|[Aa]n?|[Mm]y|[Tt]his|[Oo]ur)\s+")
_TOPIC_TAIL = re.compile(
    r"\s+(?:for|in|over|after)\s+(?:\d+|a|an|one|two|three|a\s+few)\s+"
    r"(?:minutes?|hours?|days?|weeks?|months?|years?)\b.*$|\s+(?:every\s?day|daily)\s*$",
    re.I,
)


def _repeats(template: str, topic: str) -> bool:
    """Whether ``template``'s words after the topic are already how the topic ends."""
    tail = template.split("{core}", 1)[1].strip().lower()
    return bool(tail) and topic.lower().rstrip().endswith(tail)


def rule_based_variants(title: str, language: str | None = None) -> list[str]:
    """Deterministic rewrites of a draft title.

    Topic templates are only applied to topics: a draft that is already a sentence or a
    question gets the templates that can wrap any title, plus the topic templates on what
    follows "I tried / built / spent ..." when it has that shape. Lower-case drafts also get
    a title-cased version. The templates are English: a draft in another ``language`` gets
    only the language-neutral variants (without episode numbers, one word emphasised).
    """
    if not re.search(r"\w", _strip_filler(title)):
        return []  # blank, or only filler ("(Official Video)", "Ep. 5"): no topic to wrap
    tags = _TRAILING_TAGS.search(_core(title))
    tail = tags.group(0) if tags else ""
    # no language given: a draft in another script isn't wrapped in English templates
    english = language.lower().startswith("en") if language else _latin(title)
    core = _core(title)[: len(_core(title)) - len(tail)].rstrip()
    # hashtags elsewhere ("#minecraft #shorts") go with the trailing ones, not into a template
    inner = re.findall(r"(?:^|(?<=\s))#\w+", core)
    if inner:
        core = re.sub(r"\s+", " ", re.sub(r"(?:^|(?<=\s))#\w+", "", core)).strip()
        tail = " " + " ".join(inner) + tail
    if not re.search(r"\w", core):
        return []  # only hashtags and emoji: no words to rewrite
    core = _title_case(core) if english else core  # title case is an English convention
    if not core.strip():
        return []  # nothing to rewrite (a blank draft)
    out = [t.format(core=core) for t in _CLAUSE_TEMPLATES] if english else []
    templates = _TOPIC_TEMPLATES
    topic = None
    if not english or _LISTING.match(core):
        pass  # no topic to put in a template
    elif _SENTENCE.match(core):
        match = _FIRST_PERSON.match(core)
        if match:
            # "the iPhone 17 for 30 days" -> "iPhone 17": the templates wrap a topic
            topic = _TOPIC_TAIL.sub("", _ARTICLE.sub("", match["topic"])).strip()
            topic = _title_case(topic) if topic else None
            templates = [t for t in _TOPIC_TEMPLATES if not t.startswith("I ")]
    elif not _COMPARISON.search(core):
        # "Minecraft - Ep 5 - Finale": the topic is the part before the first separator
        head = re.split(rf"\s+[{_SEP}]\s+|:\s+", core, maxsplit=1)[0]
        topic = _FORMAT_SUFFIX.sub("", head) or head
    if topic and not _COMPARISON.search(topic):
        # "X Challenge" + "{core} Challenge" would say it twice
        out += [t.format(core=topic) for t in templates if not _repeats(t, topic)]
    words = core.split()
    plain = [i for i, w in enumerate(words) if w.isalpha() and w == w[:1].upper() + w[1:].lower()]
    if plain:
        i = max(plain, key=lambda j: len(words[j]))  # one emphasised word (the whole word)
        out.append(" ".join(words[:i] + [words[i].upper()] + words[i + 1 :]))
    if core + tail != title.strip():
        out.append(core)  # draft without episode numbers / brackets, or title-cased
    out = [t.strip() + tail for t in out]
    return [t for t in dict.fromkeys(out) if t and len(t) <= 100 and t != title.strip()]


MIN_ANTHROPIC = (2, 25)  # the [llm] extra's pin


def _sdk_too_old(module) -> bool:
    try:
        version = tuple(int(p) for p in str(module.__version__).split(".")[:2])
    except (AttributeError, ValueError):
        return False
    return version < MIN_ANTHROPIC


def claude_variants(
    title: str,
    *,
    description: str = "",
    category_id: str | None = None,
    n: int = 8,
    client=None,
    language: str | None = None,
) -> list[str]:
    """Ask Claude for ``n`` alternative titles. Returns [] (with a warning) on any failure."""
    try:
        import anthropic
    except ImportError:
        log.warning("anthropic is not installed; run `pip install ytviews[llm]`")
        return []
    category = CATEGORY_NAMES.get(str(category_id), "")
    prompt = (
        f"Suggest {n} alternative YouTube titles for this video.\n\n"
        f"Draft title: {title}\n"
        + (f"Category: {category}\n" if category else "")
        + (f"Description: {description[:1500]}\n" if description else "")
        + (f"Language: {language}\n" if language else "")
        + "\nKeep each title accurate to what the video is about (no bait the video can't "
        "deliver), under 70 characters, and varied in style: some curiosity-driven, some "
        "specific/benefit-driven, some short and punchy. Write them in the draft's language."
    )
    schema = {
        "type": "object",
        "properties": {"titles": {"type": "array", "items": {"type": "string"}}},
        "required": ["titles"],
        "additionalProperties": False,
    }
    try:
        # a stalled request would hold /suggest or the planner for the SDK's 10 minutes x 3
        client = client or anthropic.Anthropic(timeout=60.0, max_retries=1)
        response = client.beta.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=4000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},
            messages=[{"role": "user", "content": prompt}],
        )
    except anthropic.APIConnectionError as exc:
        log.warning("Could not reach the Claude API: %s", exc)
        return []
    except anthropic.APIStatusError as exc:
        log.warning("Claude API error %s: %s", exc.status_code, exc.message)
        return []
    except anthropic.AnthropicError as exc:
        log.warning("Could not use the Claude API: %s", exc)
        return []
    except TypeError as exc:  # how the SDK reports missing credentials; anything else is a bug
        # "Could not resolve authentication method..." (SDK 0.x-2.x); "credentials" covers
        # rewordings that name the credential providers instead
        message = str(exc).lower()
        if "unexpected keyword argument" in message and _sdk_too_old(anthropic):
            # an SDK older than the [llm] extra's pin; with a recent one it is a bug: raised
            log.warning("The installed anthropic package is too old for title suggestions "
                        "(pip install -U 'ytviews[llm]'): %s", exc)  # fmt: skip
            return []
        if not any(w in message for w in ("authentication", "credential")):
            raise
        log.warning("No Claude API key found (set ANTHROPIC_API_KEY): %s", exc)
        return []
    if response.stop_reason == "refusal":
        log.warning("Claude declined to suggest titles for this video")
        return []
    text = next((b.text for b in response.content if b.type == "text"), "")
    try:
        titles = json.loads(text)["titles"]
    except (json.JSONDecodeError, KeyError, TypeError):
        log.warning("Unexpected response from Claude: %r", text[:200])
        return []
    return [t.strip() for t in titles if isinstance(t, str) and t.strip()][:n]


MAX_TITLE = 100  # YouTube's limit, in characters


def _same_title(title: str) -> str:
    """What makes two titles the same to a viewer: Unicode form, spacing and a trailing "!",
    "." or "…" aside (letter case is visible, so it counts)."""
    import unicodedata

    t = " ".join(unicodedata.normalize("NFC", title).split())
    return t.rstrip(" !.…") or t


def suggest_titles(
    predictor: Predictor,
    video: VideoInput,
    *,
    use_llm: bool = False,
    n_llm: int = 8,
    extra: list[str] | None = None,
    client=None,
) -> pd.DataFrame:
    """Rank the draft, rule-based variants, optional Claude variants and ``extra`` titles.

    Each title is ranked once (a copy differing only in spacing, Unicode form or a trailing
    "!" or "." is the same title), and titles YouTube would refuse (over 100 characters, or
    with "<" or ">") are left out, except the draft itself, which is always scored.
    """
    sources: dict[str, str] = {video.title: "yours"}
    seen = {_same_title(video.title)}

    def add(t: str, source: str) -> None:
        t = t.strip() if isinstance(t, str) else ""
        if not t or _same_title(t) in seen:
            return
        if len(t) > MAX_TITLE or "<" in t or ">" in t:
            log.warning("Skipping a title YouTube would not accept: %r", t[:120])
            return
        seen.add(_same_title(t))
        sources[t] = source

    for t in extra or []:
        add(t, "yours")
    for t in rule_based_variants(video.title, video.language):
        add(t, "rewrite")
    if use_llm:
        for t in claude_variants(
            video.title, description=video.description, category_id=video.category_id,
            n=n_llm, client=client, language=video.language,
        ):  # fmt: skip
            add(t, "claude")
    ranked = predictor.compare_titles(replace(video), list(sources))
    ranked.insert(1, "source", ranked["title"].map(sources))
    return ranked
