"""Round 166: a long description no longer cuts off the tags in the description text; text
that fits is exactly as before."""

import pandas as pd

from ytviews.features import description_text
from ytviews.text import clean_text

LIMIT = 1000  # characters of description text


def _text(description, tags):
    return description_text(pd.DataFrame({"description": [description], "tags": [tags]}))[0]


def test_a_long_description_keeps_its_tags():
    out = _text("chapters and links " * 200, "minecraft|survival|hardcore")
    assert len(out) <= LIMIT
    assert out.endswith("minecraft, survival, hardcore")  # was: cut off with the description


def test_text_that_fits_is_unchanged():
    d, t = "A short   description https://x.y/z", "a|b"
    assert _text(d, t) == clean_text(f"{d} a, b", max_chars=1000)


def test_very_long_tags_leave_room_for_the_description():
    out = _text("the description " * 100, "tag|" * 400)
    assert out.startswith("the description") and len(out) <= LIMIT
