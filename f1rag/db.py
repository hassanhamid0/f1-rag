"""Database connection helper."""

import psycopg

from f1rag.config import get_database_url


def connect(autocommit: bool = False) -> psycopg.Connection:
    """Open a new connection to Postgres. Use it as a context manager:

        with connect() as conn:
            conn.execute("SELECT 1")

    Leaving the `with` block commits the transaction, or rolls it back if an error was raised.
    With autocommit=True, every statement commits on its own unless wrapped in
    `with conn.transaction():`.
    """
    return psycopg.connect(get_database_url(), autocommit=autocommit)
