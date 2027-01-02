"""Round 86: what a saved model's metadata says it was trained on."""

from ytviews.pipeline import run_experiment
from ytviews.train import TrainConfig


def test_a_model_saved_without_a_refit_describes_its_train_split(synthetic_df, tmp_path):
    cfg = TrainConfig(ensemble=1, epochs=5, patience=3)
    meta = run_experiment(synthetic_df, tmp_path / "m", text_encoder="tfidf", image_encoder="none",
                          config=cfg, baselines=False, refit=False, blend=False,
                          log=lambda m: None)  # fmt: skip
    assert meta["trained_on"] == "train split"
    all_videos = synthetic_df["video_id"].nunique()
    assert meta["dataset"]["videos"] < all_videos  # was every video, test ones included
    newest = str(synthetic_df["published_at"].max())
    assert meta["dataset"]["published_range"][1] < newest  # a time split holds out the newest
