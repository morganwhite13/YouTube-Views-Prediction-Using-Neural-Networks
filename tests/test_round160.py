"""Round 160: competitor comparison and reports. Days since the last upload count from when
uploads were last listed; no pace from under a week of uploads; an in-sample channel isn't
a leader against an out-of-sample one; names are plain text in the Markdown; the models
table is sorted with a NaN error; an older likes model's median is labelled as views."""

import json

import numpy as np
import pandas as pd

import ytviews.competitors as competitors
from ytviews.competitors import ChannelComparison, compare_channels, to_markdown
from ytviews.pipeline import render_model_card
from ytviews.predictor import Predictor
from ytviews.report_html import _metrics_table, render_html


def _latest(df):
    return df.sort_values("fetched_at").drop_duplicates("video_id", keep="last")


def _ids(df, n=2):
    return df["channel_id"].value_counts().index[:n].tolist()


def test_gap_counts_from_the_last_listing_and_no_pace_from_hours(trained, synthetic_df):
    p = Predictor.load(trained[0])
    df = _latest(synthetic_df).copy()
    mine, other = _ids(df)
    rows = df["channel_id"] == mine
    listed = df.loc[rows, "fetched_at"].max()
    df.loc[rows, "channel_fetched_at"] = listed + pd.Timedelta(days=30)  # stats-only refresh
    newest = df.loc[rows, "published_at"].max()
    keep = df.index[rows][:2]  # two uploads three hours apart, the channel's only ones
    df = df[~rows | df.index.isin(keep)]
    df.loc[keep, "published_at"] = [newest - pd.Timedelta(hours=3), newest]
    res = compare_channels(p, df, [mine, other])
    gap = res.raw.at["days since last upload", res.names[0]]
    assert gap < 5 + (listed - newest).total_seconds() / 86400  # was: 30 days more
    assert np.isnan(res.raw.at["uploads per week", res.names[0]])  # was: 56 a week


def test_an_in_sample_channel_is_no_leader_against_an_out_of_sample_one(
    trained, synthetic_df, monkeypatch
):
    p = Predictor.load(trained[0])
    df = _latest(synthetic_df)
    ids = _ids(df, 3)
    monkeypatch.setattr(competitors, "_seen_in_training",
                        lambda pr, la, d, chans, recent=30: chans == [ids[0]])  # fmt: skip
    seen = {}
    real = competitors.style_hints

    def spy(raw, mine, others):
        seen["others"] = list(others)
        return real(raw, mine, others)

    monkeypatch.setattr(competitors, "style_hints", spy)
    res = compare_channels(p, df, ids)
    assert seen["others"] == []  # was: both out-of-sample channels compared with mine
    assert res.mixed_sample and any("Left out" in h for h in res.hints)


def test_names_are_plain_text_in_markdown():
    name = "<img src=x onerror=alert(1)> Top*10*|Hits"
    table = pd.DataFrame({name: ["1"], "b": ["2"]}, index=["subscribers"])
    md = to_markdown(ChannelComparison(table, table, [name, "b"], [f"{name} leads"]))
    assert "<img" not in md and "\\|Hits" in md.splitlines()[0]


def test_the_models_table_sorts_with_a_nan_error():
    def m(v):
        return {"mae_log": v, "median_factor_error": 2.0, "within_2x": 0.5, "within_10x": 0.9}

    html = _metrics_table({"A": m(0.5), "B": m(float("nan")), "C": m(0.3)})
    assert html.index(">C<") < html.index(">A<") < html.index(">B<")


def test_an_older_likes_model_labels_its_median_as_views(trained):
    meta = json.loads((trained[0] / "meta.json").read_text())
    meta["target"] = "likes"
    meta["dataset"] = {k: v for k, v in meta["dataset"].items() if k != "median_likes"}
    assert "likes per video" not in " ".join(render_html(meta).split())
    assert "Median likes per video" not in render_model_card(meta)
