"""Round 70: title terms in any script, first-person topics, batch CSV booleans."""

import pandas as pd

from ytviews.analysis import title_terms, videos_from_frame
from ytviews.suggest import rule_based_variants


def test_title_terms_keep_accented_words_whole():
    titles = ["Mi canción favorita", "Reacción a canción nueva", "Otra canción hoy",
              "Vlog del día", "Mi rutina", "Un viaje largo"]  # fmt: skip
    table = pd.DataFrame({"title": titles, "factor": [3, 2.5, 2, 0.5, 0.6, 0.7]})
    terms = set(title_terms(table, min_count=2)["term"])
    assert "canción" in terms and "canci" not in terms


def test_first_person_topics_drop_the_article_and_the_time_clause():
    out = rule_based_variants("I tried the iPhone 17 for 30 days")
    assert "Is iPhone 17 Actually Worth It?" in out
    assert not any("The iPhone 17 for 30 Days Challenge" in t or "About The" in t for t in out)


def test_history_as_of_publish_reads_yes_as_true():
    df = pd.DataFrame({"title": ["a", "b"], "history_as_of_publish": ["yes", "no"]})
    a, b = videos_from_frame(df)
    assert a.history_as_of_publish is True and b.history_as_of_publish is False
