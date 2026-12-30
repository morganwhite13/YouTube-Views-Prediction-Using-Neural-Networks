"""Runtime settings, read from the environment (and a local .env file if present)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    api_key: str | None
    data_dir: Path
    model_dir: Path

    @property
    def db_path(self) -> Path:
        return self.data_dir / "ytviews.db"

    @property
    def default_model_path(self) -> Path:
        return self.model_dir / "latest"


PATH_KEYS = {"YTVIEWS_DATA_DIR": "data", "YTVIEWS_MODEL_DIR": "models"}


def load_settings() -> Settings:
    env_file, from_file = None, {}
    try:
        from dotenv import dotenv_values, find_dotenv, load_dotenv

        # from the current directory up: with no argument it searches upward from this file,
        # which for an installed (non-editable) package is site-packages, never the project
        env_file = find_dotenv(usecwd=True) or None
        if env_file:  # load_dotenv(None) would search from this file again
            load_dotenv(env_file)  # doesn't override the real environment
            from_file = dotenv_values(env_file)
    except ImportError:  # pragma: no cover - python-dotenv is a core dependency
        pass

    def path(key: str) -> Path:
        value = Path(os.environ.get(key, PATH_KEYS[key])).expanduser()  # "~/..." is home
        # A relative path written in .env is relative to that file, as a reader of it expects:
        # run from a subfolder (notebooks/), it would otherwise point at notebooks/data.
        # (compared by value: load_dotenv copied it into os.environ, so a later call can't
        # tell it from a real environment variable any other way)
        raw = os.environ.get(key)
        if env_file and raw is not None and raw == from_file.get(key) and not value.is_absolute():
            value = Path(env_file).parent / value
        return value

    return Settings(
        api_key=os.environ.get("YOUTUBE_API_KEY") or None,
        data_dir=path("YTVIEWS_DATA_DIR"),
        model_dir=path("YTVIEWS_MODEL_DIR"),
    )
