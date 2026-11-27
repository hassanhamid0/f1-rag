"""Vector search tool: find the text chunks whose meaning is closest to a question."""

from pgvector.psycopg import register_vector

from f1rag.db import connect
from f1rag.embeddings import embed_query

DEFAULT_K = 5


def search_text(query: str, season: int | None = None, k: int = DEFAULT_K) -> list[dict]:
    """Return the k most similar chunks, optionally only from one season.

    `<=>` is pgvector's cosine *distance* operator (0 = identical meaning, 2 = opposite),
    so we ORDER BY it ascending and report similarity = 1 - distance for readability.
    """
    vector = embed_query(query)
    sql = """
        SELECT title, section, content, source_url, 1 - (embedding <=> %(v)s) AS similarity
        FROM text_chunks
        WHERE %(season)s::int IS NULL OR season = %(season)s::int
        ORDER BY embedding <=> %(v)s
        LIMIT %(k)s
    """
    with connect() as conn:
        register_vector(conn)
        rows = conn.execute(sql, {"v": vector, "season": season, "k": k}).fetchall()
    return [
        {"title": t, "section": s, "content": c, "source_url": u, "similarity": round(sim, 3)}
        for t, s, c, u, sim in rows
    ]
