from pathlib import Path


def test_a_dotenv_in_the_working_directory_is_read(tmp_path, monkeypatch):
    from ytviews.config import load_settings

    monkeypatch.delenv("YTVIEWS_DATA_DIR", raising=False)
    (tmp_path / ".env").write_text("YTVIEWS_DATA_DIR=from-dotenv\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert load_settings().data_dir.name == "from-dotenv"


def test_relative_paths_in_dotenv_are_relative_to_that_file(tmp_path, monkeypatch):
    from ytviews.config import load_settings

    monkeypatch.delenv("YTVIEWS_DATA_DIR", raising=False)
    monkeypatch.delenv("YTVIEWS_MODEL_DIR", raising=False)
    (tmp_path / ".env").write_text("YTVIEWS_DATA_DIR=./data\nYTVIEWS_MODEL_DIR=~/yt/models\n",
                                   encoding="utf-8")  # fmt: skip
    (tmp_path / "notebooks").mkdir()
    monkeypatch.chdir(tmp_path / "notebooks")  # run from a subfolder of the project
    s = load_settings()
    assert s.data_dir.resolve() == (tmp_path / "data").resolve()  # was notebooks/data
    assert s.model_dir == Path.home() / "yt" / "models"  # was a folder named "~"
    assert load_settings().data_dir.resolve() == (tmp_path / "data").resolve()  # stays so


def test_the_real_environment_still_wins_and_stays_relative_to_the_working_directory(
    tmp_path, monkeypatch
):
    from ytviews.config import load_settings

    (tmp_path / ".env").write_text("YTVIEWS_DATA_DIR=./data\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    monkeypatch.chdir(tmp_path / "sub")
    monkeypatch.setenv("YTVIEWS_DATA_DIR", "mine")
    assert load_settings().data_dir == Path("mine")
