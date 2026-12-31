"""Round 126: video CSVs read every cell as text ("NA" is a title), reject numbers as dates,
unknown yes/no values and out-of-range numbers, resolve thumbnails against the CSV's folder;
title_terms survives a NULL title."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from ytviews.analysis import read_videos_csv, title_terms, videos_from_frame


def _csv(tmp_path, text, name="v.csv"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_na_is_a_title_and_ids_keep_zeros(tmp_path):
    (v,) = read_videos_csv(_csv(tmp_path, "title,category_id,language\nNA,07,None\n"))
    assert v.title == "NA" and v.category_id == "07" and v.language == "None"  # was "no title"


@pytest.mark.parametrize("cell, says", [
    ("published_at\n1700000000", "is a number"),  # was 1970-01-01
    ("hd\nmaybe", "not yes/no"),  # was False
    ("age_days\n-7", "positive"),  # was clipped to the minimum age
    ("channel_video_count\ninf", "non-negative finite"),
])  # fmt: skip
def test_bad_cells_name_the_row(tmp_path, cell, says):
    head, value = cell.split("\n")
    with pytest.raises(ValueError, match=f"row 2: .*{says}"):
        read_videos_csv(_csv(tmp_path, f"title,{head}\nA video,{value}\n"))


def test_hd_accepts_the_apis_values():
    videos = videos_from_frame(pd.DataFrame({"title": ["a", "b"], "hd": ["hd", "sd"]}))
    assert [v.hd for v in videos] == [True, False]


def test_thumbnails_are_relative_to_the_csv(tmp_path):
    (tmp_path / "plans" / "thumbs").mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(tmp_path / "plans" / "thumbs" / "a.jpg")
    (v,) = read_videos_csv(_csv(tmp_path, "title,thumbnail_path\nA,thumbs/a.jpg\n",
                                "plans/v.csv"))  # fmt: skip
    assert v.thumbnail_path == str(tmp_path / "plans" / "thumbs" / "a.jpg")
    with pytest.raises(ValueError, match="not found"):  # was predicted without a thumbnail
        read_videos_csv(_csv(tmp_path, "title,thumbnail_path\nA,thumbs/none.jpg\n",
                             "plans/w.csv"))  # fmt: skip


def test_title_terms_with_a_null_title():
    table = pd.DataFrame({"title": ["cats are great"] * 4 + [np.nan] + ["dogs today"] * 4,
                          "factor": [2.0] * 4 + [1.0] + [0.5] * 4})  # fmt: skip
    assert "cats" in set(title_terms(table, min_count=3)["term"])  # was TypeError
