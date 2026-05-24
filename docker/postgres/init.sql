-- VeriDoc PostgreSQL schema
-- Mounted at /docker-entrypoint-initdb.d/init.sql — runs once on first container start.
-- The Python database.py also runs CREATE IF NOT EXISTS on every app startup,
-- so this file and that code must stay in sync.

-- Enable pgcrypto for gen_random_uuid() on older Postgres builds
-- (Postgres 16 has it built-in, but this is harmless to include)
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- ---------------------------------------------------------------------------
-- chunks
-- ---------------------------------------------------------------------------
-- Stores both child chunks (what gets retrieved) and parent chunks
-- (fetched at generation time for fuller context — see FAILURES.md #1).
-- text_vector is maintained automatically by Postgres via GENERATED ALWAYS AS.

CREATE TABLE IF NOT EXISTS chunks (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),

    -- chunk_id is the stable external identifier used by Qdrant and the API.
    -- Format: {document_id}_{strategy}_{index}, e.g. "report_2024_recursive_42"
    chunk_id        VARCHAR(255) UNIQUE NOT NULL,

    document_id     VARCHAR(255) NOT NULL,
    parent_id       VARCHAR(255),          -- NULL for parent chunks themselves

    text            TEXT NOT NULL,

    -- tsvector stored column: Postgres keeps it in sync with text automatically.
    -- to_tsvector('english', ...) applies stemming + stopword removal.
    text_vector     tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,

    source          VARCHAR(500),          -- original file path / URL
    chunk_index     INTEGER,               -- position within document
    strategy        VARCHAR(50),           -- recursive | semantic | parent_child

    -- Arbitrary metadata (page number, section title, doc type, etc.)
    metadata        JSONB DEFAULT '{}',

    created_at      TIMESTAMPTZ DEFAULT NOW()
);

-- ---------------------------------------------------------------------------
-- Indexes
-- ---------------------------------------------------------------------------

-- GIN index on tsvector — mandatory for @@ tsquery performance at scale
CREATE INDEX IF NOT EXISTS chunks_text_vector_gin
    ON chunks USING GIN (text_vector);

-- B-tree on document_id: used when fetching all chunks for a document
CREATE INDEX IF NOT EXISTS chunks_document_id_idx
    ON chunks (document_id);

-- Partial B-tree on parent_id: only child chunks have a parent_id,
-- so the partial index stays small and fast
CREATE INDEX IF NOT EXISTS chunks_parent_id_idx
    ON chunks (parent_id)
    WHERE parent_id IS NOT NULL;

-- ---------------------------------------------------------------------------
-- BM25 helper view
-- ---------------------------------------------------------------------------
-- Convenience for ad-hoc BM25 queries during development.
-- Production queries go through the Python retrieval layer.

CREATE OR REPLACE VIEW bm25_search AS
SELECT
    chunk_id,
    document_id,
    source,
    text,
    ts_rank(text_vector, query) AS bm25_rank
FROM
    chunks,
    websearch_to_tsquery('english', '') query   -- replace '' with actual query at call time
WHERE
    text_vector @@ query
ORDER BY
    bm25_rank DESC;
