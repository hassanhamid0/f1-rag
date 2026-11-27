"""Central place for settings. Everything secret comes from environment variables (.env)."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # reads .env in the project root, if present

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"{name} is not set. Copy .env.example to .env and fill it in.")
    return value


def get_database_url() -> str:
    return require_env("DATABASE_URL")


def get_readonly_database_url() -> str:
    return require_env("READONLY_DATABASE_URL")
