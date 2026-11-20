"""Central place for settings. Everything secret comes from environment variables (.env)."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # reads .env in the project root, if present

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def get_database_url() -> str:
    url = os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL is not set. Copy .env.example to .env and fill it in.")
    return url
