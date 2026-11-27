"""Text-to-SQL tool: run an LLM-written SELECT query safely and return the rows.

Safety layers (defence in depth: each one alone would be weaker):
  1. Connects as `f1rag_reader`, a Postgres user with SELECT-only permissions
     (sql/readonly_role.sql). The database itself rejects any write.
  2. Runs inside a READ ONLY transaction with a statement timeout, so slow queries are killed.
  3. Rejects multiple statements and caps how many rows go back to the LLM.
"""

import psycopg

from f1rag.config import get_readonly_database_url

MAX_ROWS = 50
TIMEOUT_MS = 5000
TABLES = ["circuits", "drivers", "constructors", "races", "results", "qualifying",
          "driver_standings", "constructor_standings"]


def describe_schema() -> str:
    """Build a compact schema description for the LLM, straight from the live database.

    Reading it from Postgres (instead of hard-coding it in a prompt) means the description
    can never drift out of sync with the real tables. It includes the COMMENT ON notes
    from schema.sql, which tell the LLM things like "position NULL = not classified".
    """
    query = """
        SELECT c.table_name, c.column_name, c.data_type,
               col_description(format('%%I', c.table_name)::regclass, c.ordinal_position),
               obj_description(format('%%I', c.table_name)::regclass, 'pg_class')
        FROM information_schema.columns c
        WHERE c.table_schema = 'public' AND c.table_name = ANY(%s)
        ORDER BY array_position(%s, c.table_name::text), c.ordinal_position
    """
    with psycopg.connect(get_readonly_database_url()) as conn:
        rows = conn.execute(query, (TABLES, TABLES)).fetchall()

    lines, current_table = [], None
    for table, column, data_type, column_note, table_note in rows:
        if table != current_table:
            lines.append(f"\nTABLE {table}" + (f"  -- {table_note}" if table_note else ""))
            current_table = table
        lines.append(f"  {column} {data_type}" + (f"  -- {column_note}" if column_note else ""))
    return "\n".join(lines).strip()


def run_sql(sql: str) -> dict:
    """Execute a read-only query. Returns {'columns', 'rows', 'truncated'} or {'error'}.

    Errors are returned (not raised) on purpose: the LLM sees the error message and can
    fix its query and try again, which it often does successfully.
    """
    sql = sql.strip().rstrip(";")
    if ";" in sql:
        return {"error": "Only a single SQL statement is allowed."}

    try:
        with psycopg.connect(get_readonly_database_url()) as conn:
            conn.read_only = True
            conn.execute(f"SET statement_timeout = {TIMEOUT_MS}")
            cur = conn.execute(sql)
            columns = [d.name for d in cur.description] if cur.description else []
            rows = cur.fetchmany(MAX_ROWS + 1)
    except psycopg.Error as exc:
        return {"error": str(exc).strip()}

    return {
        "columns": columns,
        # str() turns Decimals, dates etc. into plain text the LLM can read.
        "rows": [[None if v is None else str(v) for v in row] for row in rows[:MAX_ROWS]],
        "truncated": len(rows) > MAX_ROWS,
    }
