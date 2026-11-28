"""Integration test: hybrid search surfaces a keyword match that vector search ranks low."""

import numpy as np
import psycopg
import pytest
from pgvector.psycopg import register_vector

from f1rag.config import get_database_url
from f1rag.tools import vector_tool


def database_available() -> bool:
    try:
        with psycopg.connect(get_database_url(), connect_timeout=3) as conn:
            conn.execute("SELECT content_tsv FROM text_chunks LIMIT 1")
        return True
    except Exception:
        return False


pytestmark = [pytest.mark.db,
              pytest.mark.skipif(not database_available(), reason="no f1rag database")]

SEASON = 1950  # a season with no real chunks, so the test only sees its own rows


def unit(seed: int) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=384)
    return v / np.linalg.norm(v)


@pytest.fixture
def chunks(monkeypatch):
    query_vector = unit(0)
    near = query_vector + 0.05 * unit(1)       # semantically close, no keyword match
    far = unit(2)                              # semantically far, but has the rare keyword
    rows = [("Test > Race: the leaders pitted together under the safety car.",
             near / np.linalg.norm(near)),
            ("Test > Protest: Mercedes protested after lapped cars were told to unlap.", far)]
    monkeypatch.setattr(vector_tool, "embed_query", lambda q: query_vector)
    with psycopg.connect(get_database_url(), autocommit=True) as conn:
        register_vector(conn)
        for i, (content, vec) in enumerate(rows):
            conn.execute("INSERT INTO text_chunks (source_url, title, season, round, section, "
                         "chunk_index, content, embedding) VALUES ('test://hybrid', 'Test', %s, 1, "
                         "'x', %s, %s, %s)", (SEASON, i, content, vec))
    yield
    with psycopg.connect(get_database_url(), autocommit=True) as conn:
        conn.execute("DELETE FROM text_chunks WHERE source_url = 'test://hybrid'")


def test_vector_only_ranks_the_keyword_match_last(chunks):
    hits = vector_tool.search_text("why did Mercedes protest the unlap", season=SEASON,
                                   mode="vector")
    assert "unlap" in hits[-1]["content"]


def test_hybrid_puts_the_keyword_match_first(chunks):
    hits = vector_tool.search_text("why did Mercedes protest the unlap", season=SEASON)
    assert "unlap" in hits[0]["content"]
