"""
Reciprocal Rank Fusion - custom implementation.
We own this, not LlamaIndex. Seniors will ask.

RRF formula: score(d) = sum(weight_i / (k + rank_i(d))) for each ranked list i
k=60 is the standard constant (Cormack et al. 2009), tunable via config.
"""
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ScoredChunk:
    chunk_id: str
    text: str
    metadata: dict
    score: float = 0.0
    dense_rank: int | None = None
    bm25_rank: int | None = None
    rerank_score: float | None = None
    source: str = ""


def reciprocal_rank_fusion(
    dense_results: list[ScoredChunk],
    bm25_results: list[ScoredChunk],
    k: int = 60,
    dense_weight: float = 0.6,
    bm25_weight: float = 0.4,
) -> list[ScoredChunk]:
    """
    Fuse dense and BM25 ranked lists using RRF.

    Args:
        dense_results: Chunks ranked by vector similarity (best first)
        bm25_results:  Chunks ranked by BM25 score (best first)
        k:             RRF constant - higher = less aggressive rank penalisation
        dense_weight:  Weight multiplier for dense scores
        bm25_weight:   Weight multiplier for BM25 scores

    Returns:
        Fused list sorted by RRF score descending
    """
    scores: dict[str, float] = {}
    chunks: dict[str, ScoredChunk] = {}

    # Score from dense list
    for rank, chunk in enumerate(dense_results, start=1):
        rrf_score = dense_weight * (1.0 / (k + rank))
        scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + rrf_score
        chunk.dense_rank = rank
        chunks[chunk.chunk_id] = chunk

    # Score from BM25 list
    for rank, chunk in enumerate(bm25_results, start=1):
        rrf_score = bm25_weight * (1.0 / (k + rank))
        scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + rrf_score
        if chunk.chunk_id not in chunks:
            chunks[chunk.chunk_id] = chunk
        chunks[chunk.chunk_id].bm25_rank = rank

    # Attach final RRF scores and sort
    fused = []
    for chunk_id, score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
        chunk = chunks[chunk_id]
        chunk.score = round(score, 6)
        fused.append(chunk)

    return fused


def explain_fusion(
    chunk: ScoredChunk,
    k: int = 60,
    dense_weight: float = 0.6,
    bm25_weight: float = 0.4,
) -> dict:
    """
    Returns a human-readable breakdown of why this chunk ranked where it did.
    Used in the observability dashboard.

    Weights must match the values passed to reciprocal_rank_fusion — callers
    are responsible for passing them consistently.
    """
    breakdown = {"chunk_id": chunk.chunk_id, "final_rrf_score": chunk.score}
    if chunk.dense_rank is not None:
        breakdown["dense_rank"] = chunk.dense_rank
        breakdown["dense_rrf_contribution"] = round(dense_weight / (k + chunk.dense_rank), 6)
    if chunk.bm25_rank is not None:
        breakdown["bm25_rank"] = chunk.bm25_rank
        breakdown["bm25_rrf_contribution"] = round(bm25_weight / (k + chunk.bm25_rank), 6)
    breakdown["appeared_in"] = []
    if chunk.dense_rank:
        breakdown["appeared_in"].append("dense")
    if chunk.bm25_rank:
        breakdown["appeared_in"].append("bm25")
    return breakdown
