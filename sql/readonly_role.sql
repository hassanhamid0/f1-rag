-- A database user that can only read the structured F1 tables.
-- The text-to-SQL tool connects as this user, so even if the LLM writes a harmful query
-- (DROP, DELETE, UPDATE...), Postgres itself refuses to run it.
-- Run once as an admin:  psql -d f1rag -f sql/readonly_role.sql

DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'f1rag_reader') THEN
        CREATE ROLE f1rag_reader LOGIN;
    END IF;
END $$;

GRANT CONNECT ON DATABASE f1rag TO f1rag_reader;
GRANT USAGE ON SCHEMA public TO f1rag_reader;
GRANT SELECT ON circuits, drivers, constructors, races, results, qualifying,
                driver_standings, constructor_standings TO f1rag_reader;
