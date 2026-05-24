"""
Storage layer initialisation.

Two clients:
  - AsyncEngine (SQLAlchemy + asyncpg) for PostgreSQL BM25 queries
  - AsyncQdrantClient for dense vector retrieval

Both are module-level singletons created once at startup via init_db().
Callers import get_pg_session() and get_qdrant() rather than the raw clients.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy import text
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    HnswConfigDiff,
    OptimizersConfigDiff,
    VectorParams,
)

from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

# --- Module-level singletons (None until init_db() is called) ---
_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None
_qdrant: AsyncQdrantClient | None = None


# ---------------------------------------------------------------------------
# PostgreSQL
# ---------------------------------------------------------------------------

async def init_postgres() -> None:
    """Create the async engine and run the schema migration."""
    global _engine, _session_factory

    _engine = create_async_engine(
        settings.postgres_url,
        echo=settings.debug,
        pool_size=5,
        max_overflow=10,
        pool_pre_ping=True,   # detect stale connections before handing them out
    )
    _session_factory = async_sessionmaker(_engine, expire_on_commit=False)

    async with _engine.begin() as conn:
        await conn.run_sync(_create_schema)

    logger.info("PostgreSQL initialised — chunks table ready")


def _create_schema(conn):
    """
    Synchronous schema creation executed inside run_sync.
    Uses raw SQL so we can use PostgreSQL-specific DDL (tsvector, GIN, gen_random_uuid).
    """
    conn.execute(text("""
        CREATE TABLE IF NOT EXISTS chunks (
            id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
            chunk_id        VARCHAR(255) UNIQUE NOT NULL,
            document_id     VARCHAR(255) NOT NULL,
            parent_id       VARCHAR(255),
            text            TEXT NOT NULL,
            -- GEN ALWAYS AS ensures tsvector stays in sync with text automatically
            text_vector     tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
            source          VARCHAR(500),
            chunk_index     INTEGER,
            strategy        VARCHAR(50),    -- recursive | semantic | parent_child
            metadata        JSONB DEFAULT '{}',
            created_at      TIMESTAMPTZ DEFAULT NOW()
        )
    """))

    # GIN index on tsvector — required for fast @@ tsquery lookups
    conn.execute(text("""
        CREATE INDEX IF NOT EXISTS chunks_text_vector_gin
        ON chunks USING GIN (text_vector)
    """))

    # B-tree indexes for common filter/join patterns
    conn.execute(text("""
        CREATE INDEX IF NOT EXISTS chunks_document_id_idx ON chunks (document_id)
    """))
    conn.execute(text("""
        CREATE INDEX IF NOT EXISTS chunks_parent_id_idx ON chunks (parent_id)
        WHERE parent_id IS NOT NULL
    """))


@asynccontextmanager
async def get_pg_session() -> AsyncGenerator[AsyncSession, None]:
    """Async context manager yielding a database session."""
    if _session_factory is None:
        raise RuntimeError("Database not initialised — call init_postgres() first")
    async with _session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


# ---------------------------------------------------------------------------
# Qdrant
# ---------------------------------------------------------------------------

async def init_qdrant() -> None:
    """Connect to Qdrant and ensure the collection exists with correct config."""
    global _qdrant

    _qdrant = AsyncQdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key or None,
        timeout=30,
    )

    collections_response = await _qdrant.get_collections()
    existing = {c.name for c in collections_response.collections}

    if settings.qdrant_collection not in existing:
        await _qdrant.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=VectorParams(
                size=settings.embedding_dimension,   # 3072 for text-embedding-3-large
                distance=Distance.COSINE,
            ),
            hnsw_config=HnswConfigDiff(
                m=16,            # number of bi-directional links per node
                ef_construct=100,  # size of dynamic candidate list during index build
                # Higher ef_construct = better recall, slower indexing
            ),
            optimizers_config=OptimizersConfigDiff(
                # Delay indexing until enough vectors exist to make HNSW worthwhile;
                # prevents the lazy-build latency spike on first query (see FAILURES.md #5)
                indexing_threshold=20_000,
            ),
        )
        logger.info(
            "Created Qdrant collection '%s' (%d-dim cosine HNSW)",
            settings.qdrant_collection,
            settings.embedding_dimension,
        )
    else:
        logger.info("Qdrant collection '%s' already exists", settings.qdrant_collection)


def get_qdrant() -> AsyncQdrantClient:
    """Return the shared Qdrant client. Raises if init_qdrant() hasn't been called."""
    if _qdrant is None:
        raise RuntimeError("Qdrant not initialised — call init_qdrant() first")
    return _qdrant


# ---------------------------------------------------------------------------
# Unified startup / shutdown (called from app lifespan)
# ---------------------------------------------------------------------------

async def init_db() -> None:
    """Initialise both storage backends. Call once at application startup."""
    await init_postgres()
    await init_qdrant()
    logger.info("Storage layer ready")


async def close_db() -> None:
    """Gracefully close connections. Call at application shutdown."""
    global _engine, _qdrant
    if _engine is not None:
        await _engine.dispose()
        _engine = None
    if _qdrant is not None:
        await _qdrant.close()
        _qdrant = None
    logger.info("Storage layer closed")
