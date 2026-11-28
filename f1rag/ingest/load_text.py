"""Build the text corpus: fetch Wikipedia articles, chunk them, embed them, store in pgvector.

Usage:
    python -m f1rag.ingest.load_text

Articles: one per race already in the `races` table (e.g. '2024 Italian Grand Prix'), plus one
season overview per season (e.g. '2024 Formula One World Championship').
Run load_structured first, since the list of races comes from the database.
"""

from pgvector.psycopg import register_vector

from f1rag.config import PROJECT_ROOT
from f1rag.db import connect
from f1rag.embeddings import embed_documents
from f1rag.ingest.chunking import chunk_article
from f1rag.ingest.wikipedia import article_url, get_article

SCHEMA_FILE = PROJECT_ROOT / "sql" / "schema.sql"


def list_articles(conn) -> list[tuple[str, int, int | None]]:
    """(title, season, round) for every article we want. round is None for season overviews."""
    races = conn.execute("SELECT season, round, name FROM races ORDER BY season, round").fetchall()
    articles = [(f"{season} {name}", season, rnd) for season, rnd, name in races]
    for season in sorted({season for season, _, _ in races}):
        articles.append((f"{season} Formula One World Championship", season, None))
    return articles


def main() -> None:
    # autocommit: each standalone statement commits immediately, and each
    # `with conn.transaction()` block below is a real, independent transaction.
    with connect(autocommit=True) as conn:
        conn.execute(SCHEMA_FILE.read_text())
        register_vector(conn)  # teach psycopg how to send Python lists as VECTOR values

        total_chunks = 0
        for title, season, rnd in list_articles(conn):
            text = get_article(title)
            if not text:
                print(f"  missing on Wikipedia, skipped: {title}")
                continue
            chunks = chunk_article(title, text)
            vectors = embed_documents([c.content for c in chunks])

            url = article_url(title)
            with conn.transaction():
                # Replace this article's chunks entirely, so re-running never leaves stale or
                # duplicate chunks behind (e.g. after changing the chunking settings).
                conn.execute("DELETE FROM text_chunks WHERE source_url = %s", (url,))
                with conn.cursor() as cur:
                    cur.executemany(
                        """
                        INSERT INTO text_chunks (source_url, title, season, round, section,
                                                 chunk_index, content, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        [(url, title, season, rnd, c.section, i, c.content, v)
                         for i, (c, v) in enumerate(zip(chunks, vectors, strict=True))],
                    )
            total_chunks += len(chunks)
            print(f"{title}: {len(chunks)} chunks")
        print(f"Done: {total_chunks} chunks stored.")


if __name__ == "__main__":
    main()
