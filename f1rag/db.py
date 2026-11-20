"""Database connection helper."""

import psycopg

from f1rag.config import get_database_url


def connect() -> psycopg.Connection:
    """Open a new connection to Postgres (Supabase). Use it as a context manager:

        with connect() as conn:
            conn.execute("SELECT 1")

    Leaving the `with` block commits the transaction, or rolls it back if an error was raised.
    """
    return psycopg.connect(get_database_url())
