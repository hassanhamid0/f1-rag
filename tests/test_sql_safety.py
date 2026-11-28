"""Integration tests: the text-to-SQL safety layers, against a real Postgres.

Needs READONLY_DATABASE_URL pointing at a database with sql/schema.sql and
sql/readonly_role.sql applied. Skipped automatically if the database isn't reachable.
"""

import psycopg
import pytest

from f1rag.config import get_readonly_database_url
from f1rag.tools import sql_tool


def database_available() -> bool:
    try:
        with psycopg.connect(get_readonly_database_url(), connect_timeout=3) as conn:
            conn.execute("SELECT 1 FROM races LIMIT 1")
        return True
    except Exception:
        return False


pytestmark = [pytest.mark.db,
              pytest.mark.skipif(not database_available(), reason="no f1rag database")]


def test_select_works():
    result = sql_tool.run_sql("SELECT 1 AS one")
    assert result["columns"] == ["one"] and result["rows"] == [["1"]]


def test_writes_are_rejected():
    for statement in ["DROP TABLE races", "DELETE FROM races", "UPDATE races SET name = 'x'"]:
        assert "error" in sql_tool.run_sql(statement)


def test_stacked_statements_are_rejected():
    assert "single SQL statement" in sql_tool.run_sql("SELECT 1; DELETE FROM races")["error"]


def test_slow_queries_time_out():
    assert "timeout" in sql_tool.run_sql("SELECT pg_sleep(10)")["error"]


def test_row_cap():
    result = sql_tool.run_sql("SELECT generate_series(1, 500)")
    assert len(result["rows"]) == sql_tool.MAX_ROWS and result["truncated"]


def test_tables_outside_the_allow_list_are_invisible():
    assert "permission denied" in sql_tool.run_sql("SELECT * FROM text_chunks")["error"]
    assert "permission denied" in sql_tool.run_sql("SELECT * FROM answer_cache")["error"]


def test_errors_are_returned_not_raised():
    assert "does not exist" in sql_tool.run_sql("SELECT nonsense FROM races")["error"]


def test_schema_description_includes_comments():
    description = sql_tool.describe_schema()
    assert "TABLE results" in description and "not classified" in description
