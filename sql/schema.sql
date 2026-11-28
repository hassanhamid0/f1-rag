-- Structured F1 data (source: Jolpica / Ergast-compatible API).
-- Safe to re-run: every statement uses IF NOT EXISTS.
--
-- The COMMENT ON statements are deliberate: later, the text-to-SQL tool will read these
-- descriptions and give them to the LLM so it understands what each table and column means.

-- ---------- Reference tables (things that exist independently of any race) ----------

CREATE TABLE IF NOT EXISTS circuits (
    circuit_id  TEXT PRIMARY KEY,           -- e.g. 'monza'
    name        TEXT NOT NULL,              -- e.g. 'Autodromo Nazionale di Monza'
    locality    TEXT,
    country     TEXT,
    lat         DOUBLE PRECISION,
    lng         DOUBLE PRECISION
);

CREATE TABLE IF NOT EXISTS drivers (
    driver_id        TEXT PRIMARY KEY,      -- e.g. 'max_verstappen'
    code             TEXT,                  -- three-letter code, e.g. 'VER'
    permanent_number INTEGER,
    first_name       TEXT NOT NULL,
    last_name        TEXT NOT NULL,
    date_of_birth    DATE,
    nationality      TEXT
);

CREATE TABLE IF NOT EXISTS constructors (
    constructor_id TEXT PRIMARY KEY,        -- e.g. 'red_bull'
    name           TEXT NOT NULL,           -- e.g. 'Red Bull'
    nationality    TEXT
);

-- ---------- Races ----------

CREATE TABLE IF NOT EXISTS races (
    race_id    INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    season     INTEGER NOT NULL,
    round      INTEGER NOT NULL,
    name       TEXT NOT NULL,               -- e.g. 'Italian Grand Prix'
    circuit_id TEXT NOT NULL REFERENCES circuits (circuit_id),
    race_date  DATE NOT NULL,
    UNIQUE (season, round)
);

-- ---------- Per-race results (one row per driver per race) ----------

CREATE TABLE IF NOT EXISTS results (
    race_id             INTEGER NOT NULL REFERENCES races (race_id),
    driver_id           TEXT NOT NULL REFERENCES drivers (driver_id),
    constructor_id      TEXT NOT NULL REFERENCES constructors (constructor_id),
    car_number          INTEGER,
    grid                INTEGER,            -- starting position; 0 = started from pit lane
    position            INTEGER,            -- finishing position; NULL if not classified
    position_text       TEXT,               -- '1'..'20', or 'R' retired, 'D' disqualified, etc.
    points              NUMERIC(5, 2) NOT NULL DEFAULT 0,
    laps                INTEGER,            -- laps completed
    status              TEXT,               -- 'Finished', '+1 Lap', 'Engine', 'Collision', ...
    race_time_ms        BIGINT,             -- total race time in ms (only for drivers on lead lap)
    fastest_lap_rank    INTEGER,            -- 1 = fastest lap of the race
    fastest_lap_number  INTEGER,
    fastest_lap_time_ms INTEGER,
    PRIMARY KEY (race_id, driver_id)
);

CREATE TABLE IF NOT EXISTS qualifying (
    race_id        INTEGER NOT NULL REFERENCES races (race_id),
    driver_id      TEXT NOT NULL REFERENCES drivers (driver_id),
    constructor_id TEXT NOT NULL REFERENCES constructors (constructor_id),
    position       INTEGER,
    q1_time_ms     INTEGER,
    q2_time_ms     INTEGER,                 -- NULL if eliminated in Q1
    q3_time_ms     INTEGER,                 -- NULL if eliminated in Q1 or Q2
    PRIMARY KEY (race_id, driver_id)
);

-- ---------- End-of-season championship standings ----------

CREATE TABLE IF NOT EXISTS driver_standings (
    season         INTEGER NOT NULL,
    driver_id      TEXT NOT NULL REFERENCES drivers (driver_id),
    constructor_id TEXT REFERENCES constructors (constructor_id),  -- team at season end
    position       INTEGER,
    points         NUMERIC(6, 2) NOT NULL,
    wins           INTEGER NOT NULL,
    PRIMARY KEY (season, driver_id)
);

CREATE TABLE IF NOT EXISTS constructor_standings (
    season         INTEGER NOT NULL,
    constructor_id TEXT NOT NULL REFERENCES constructors (constructor_id),
    position       INTEGER,
    points         NUMERIC(6, 2) NOT NULL,
    wins           INTEGER NOT NULL,
    PRIMARY KEY (season, constructor_id)
);

-- ---------- Unstructured text for vector search ----------

-- pgvector adds the VECTOR column type and similarity operators to Postgres.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS text_chunks (
    chunk_id    INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_url  TEXT NOT NULL,              -- where the text came from (for citations)
    title       TEXT NOT NULL,              -- article title, e.g. '2024 Italian Grand Prix'
    season      INTEGER,
    round       INTEGER,                    -- NULL for season-overview articles
    section     TEXT,                       -- e.g. 'Race', 'Qualifying'
    chunk_index INTEGER NOT NULL,           -- position of this chunk within its article
    content     TEXT NOT NULL,
    embedding   VECTOR(384) NOT NULL,       -- produced by the bge-small-en-v1.5 model
    UNIQUE (source_url, chunk_index)
);

-- An HNSW index makes nearest-neighbour search fast (approximate, but very accurate),
-- instead of comparing the query against every chunk one by one.
CREATE INDEX IF NOT EXISTS text_chunks_embedding_idx
    ON text_chunks USING hnsw (embedding vector_cosine_ops);

-- Full-text search for the keyword half of hybrid search. A generated column keeps the
-- searchable form (stemmed words, stop-words removed) in sync with `content` automatically.
ALTER TABLE text_chunks ADD COLUMN IF NOT EXISTS content_tsv TSVECTOR
    GENERATED ALWAYS AS (to_tsvector('english', content)) STORED;
CREATE INDEX IF NOT EXISTS text_chunks_content_tsv_idx ON text_chunks USING gin (content_tsv);

-- ---------- App tables: answer cache and query log ----------

-- Exact-match cache of final answers. key = hash of (model + normalised question).
CREATE TABLE IF NOT EXISTS answer_cache (
    cache_key  TEXT PRIMARY KEY,
    question   TEXT NOT NULL,
    model      TEXT NOT NULL,
    answer     JSONB NOT NULL,              -- answer text + tool calls, to replay in the UI
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- One row per question asked through the app: usage metrics and the daily token budget.
CREATE TABLE IF NOT EXISTS query_log (
    id         INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    asked_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    session_id TEXT NOT NULL,
    question   TEXT NOT NULL,
    tools      TEXT[] NOT NULL,
    latency_s  REAL NOT NULL,
    tokens     INTEGER NOT NULL,
    cached     BOOLEAN NOT NULL
);
CREATE INDEX IF NOT EXISTS query_log_asked_at_idx ON query_log (asked_at);

-- ---------- Descriptions for the LLM ----------

COMMENT ON TABLE races IS 'One row per Grand Prix. Identify a race by (season, round) or by name + season.';
COMMENT ON TABLE results IS 'Race finishing results, one row per driver per race. Sprint races are not included.';
COMMENT ON TABLE qualifying IS 'Qualifying results, one row per driver per race weekend.';
COMMENT ON TABLE driver_standings IS 'Final drivers championship standings at the end of each season.';
COMMENT ON TABLE constructor_standings IS 'Final constructors championship standings at the end of each season.';
COMMENT ON COLUMN results.position IS 'Finishing position. NULL means the driver was not classified (e.g. retired).';
COMMENT ON COLUMN results.grid IS 'Starting grid position. 0 means the driver started from the pit lane.';
COMMENT ON COLUMN results.fastest_lap_rank IS '1 means this driver set the fastest lap of the race.';
COMMENT ON COLUMN results.race_time_ms IS 'Total race time in milliseconds. NULL for lapped or retired drivers.';
COMMENT ON COLUMN results.fastest_lap_time_ms IS 'Driver''s fastest lap time in milliseconds.';
