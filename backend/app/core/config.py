from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # App
    app_name: str = "VeriDoc"
    app_version: str = "0.1.0"
    debug: bool = False

    # API Keys — optional at startup, fail gracefully at query time if missing
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    cohere_api_key: str = ""

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_collection: str = "veridoc"

    # PostgreSQL (BM25)
    postgres_url: str = "postgresql+asyncpg://veridoc:veridoc@localhost:5432/veridoc"

    # Chunking
    chunk_size: int = 512
    chunk_overlap: int = 64
    parent_chunk_size: int = 1024

    # Retrieval
    top_k_dense: int = 20
    top_k_bm25: int = 20
    top_k_rerank: int = 5
    rrf_k: int = 60                    # RRF constant - tuned empirically (Cormack et al. 2009)
    rrf_dense_weight: float = 0.6
    rrf_bm25_weight: float = 0.4

    # Hallucination guard
    min_confidence: float = 0.70       # refuse below this threshold
    # faithfulness_model names the HuggingFace NLI model intended for production
    # faithfulness checking. The guard currently uses span matching as a lightweight
    # proxy. Wiring the actual model is deferred to Phase 4.
    faithfulness_model: str = "vectara/hallucination_evaluation_model"

    # LLM
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.0       # deterministic for RAG
    max_tokens: int = 1024

    # Embedding
    embedding_model: str = "text-embedding-3-large"
    embedding_dimension: int = 3072

    class Config:
        env_file = ".env"


@lru_cache
def get_settings() -> Settings:
    return Settings()
