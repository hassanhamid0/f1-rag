"""Text search tool: hybrid (vector + keyword) search over race-report chunks.

- Vector search finds passages with similar *meaning*, even with no words in common.
- Keyword search (Postgres full-text search) finds passages sharing exact, rare words
  ("unlap", "Masi") that an embedding can blur away.

The two ranked lists are merged with Reciprocal Rank Fusion (RRF): a chunk scores
1 / (RRF_K + rank) in each list it appears in, and the scores are summed. RRF uses only
ranks, so cosine similarities and keyword scores (different scales) never need comparing.
"""

from pgvector.psycopg import register_vector

from f1rag.db import connect
from f1rag.embeddings import embed_query

DEFAULT_K = 5
CANDIDATES = 20  # how deep each list goes before fusion
RRF_K = 60       # the standard RRF constant; damps the advantage of rank 1 over rank 2

HYBRID_SQL = """
WITH vector AS (
    SELECT chunk_id, ROW_NUMBER() OVER (ORDER BY embedding <=> %(v)s) AS rank
    FROM text_chunks
    WHERE %(season)s::int IS NULL OR season = %(season)s::int
    ORDER BY embedding <=> %(v)s
    LIMIT %(n)s
),
keyword AS (
    -- plainto_tsquery ANDs the words; swapping & for | lets a chunk match on any of them,
    -- and ts_rank then favours chunks matching more (and rarer) words.
    SELECT chunk_id, ROW_NUMBER() OVER (ORDER BY ts_rank(content_tsv, q) DESC) AS rank
    FROM text_chunks,
         CAST(replace(plainto_tsquery('english', %(query)s)::text, '&', '|') AS tsquery) AS q
    WHERE content_tsv @@ q AND (%(season)s::int IS NULL OR season = %(season)s::int)
    ORDER BY ts_rank(content_tsv, q) DESC
    LIMIT %(n)s
),
fused AS (
    SELECT chunk_id, SUM(1.0 / (%(rrf_k)s + rank)) AS score
    FROM (SELECT * FROM vector UNION ALL SELECT * FROM keyword) AS both_lists
    GROUP BY chunk_id
)
SELECT t.title, t.section, t.content, t.source_url, f.score
FROM fused f JOIN text_chunks t USING (chunk_id)
ORDER BY f.score DESC
LIMIT %(k)s
"""

VECTOR_SQL = """
SELECT title, section, content, source_url, 1 - (embedding <=> %(v)s) AS score
FROM text_chunks
WHERE %(season)s::int IS NULL OR season = %(season)s::int
ORDER BY embedding <=> %(v)s
LIMIT %(k)s
"""


def search_text(query: str, season: int | None = None, k: int = DEFAULT_K,
                mode: str = "hybrid") -> list[dict]:
    """Return the k best chunks, optionally only from one season.

    mode="vector" runs pure vector search (kept for comparison in evals).
    """
    params = {"v": embed_query(query), "query": query, "season": season, "k": k,
              "n": CANDIDATES, "rrf_k": RRF_K}
    with connect() as conn:
        register_vector(conn)
        rows = conn.execute(HYBRID_SQL if mode == "hybrid" else VECTOR_SQL, params).fetchall()
    return [
        {"title": t, "section": s, "content": c, "source_url": u, "score": round(float(sc), 4)}
        for t, s, c, u, sc in rows
    ]
