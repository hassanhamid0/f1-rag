"""Fetch plain-text Wikipedia articles (free, no API key) with an on-disk cache."""

import json
import time

import requests

from f1rag.config import DATA_DIR

API_URL = "https://en.wikipedia.org/w/api.php"
# Wikipedia asks API clients to identify themselves with a descriptive User-Agent.
HEADERS = {"User-Agent": "f1-rag-portfolio/0.1 (educational RAG project)"}
CACHE_DIR = DATA_DIR / "raw" / "wikipedia"


def article_url(title: str) -> str:
    return "https://en.wikipedia.org/wiki/" + title.replace(" ", "_")


def get_article(title: str) -> str | None:
    """Return the article's plain text (with '== Section ==' headings), or None if missing."""
    cache_file = CACHE_DIR / f"{title.replace(' ', '_').replace('/', '_')}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text())["text"]

    params = {
        "action": "query", "prop": "extracts", "explaintext": 1, "redirects": 1,
        "titles": title, "format": "json", "formatversion": 2,
    }
    for attempt in range(5):
        response = requests.get(API_URL, params=params, headers=HEADERS, timeout=30)
        if response.status_code == 429:  # rate limited: wait as long as the server asks
            time.sleep(int(response.headers.get("Retry-After", 2 ** attempt * 5)))
            continue
        response.raise_for_status()
        break
    else:
        raise RuntimeError(f"Still rate limited after 5 attempts: {title}")
    page = response.json()["query"]["pages"][0]
    text = None if page.get("missing") else page.get("extract")
    time.sleep(1.0)  # be polite to a free service

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps({"title": title, "text": text}))
    return text
