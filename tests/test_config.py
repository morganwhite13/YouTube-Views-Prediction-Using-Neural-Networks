def test_a_dotenv_in_the_working_directory_is_read(tmp_path, monkeypatch):
    from ytviews.config import load_settings

    monkeypatch.delenv("YTVIEWS_DATA_DIR", raising=False)
    (tmp_path / ".env").write_text("YTVIEWS_DATA_DIR=from-dotenv\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert load_settings().data_dir.name == "from-dotenv"
