from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from app.core.config import get_settings
from app.observability.trace import QueryTrace
from app.retrieval.rrf import reciprocal_rank_fusion, explain_fusion
from app.retrieval.hallucination_guard import run_guard, GuardVerdict
import time

router = APIRouter()
settings = get_settings()


class QueryRequest(BaseModel):
    query: str
    top_k: int = 5
    use_hyde: bool = True
    use_rerank: bool = True


class QueryResponse(BaseModel):
    answer: str | None
    refused: bool
    refusal_reason: str | None
    citations: list[dict]
    trace: dict              # full observability trace


@router.post("/", response_model=QueryResponse)
async def query_documents(req: QueryRequest):
    trace = QueryTrace(original_query=req.query)
    t_start = time.perf_counter()

    # --- Stage 1: Query transform (HyDE + multi-query) ---
    t = time.perf_counter()
    # TODO: implement HyDE and multi-query expansion (Phase 4)
    trace.rewritten_queries = [req.query]
    trace.record_stage("query_transform", (time.perf_counter() - t) * 1000)

    # --- Stage 2: Hybrid retrieval ---
    t = time.perf_counter()
    # TODO: call Qdrant (dense) + PostgreSQL (BM25) (Phase 4)
    dense_results = []
    bm25_results  = []
    trace.dense_candidates = len(dense_results)
    trace.bm25_candidates  = len(bm25_results)
    trace.record_stage("retrieval", (time.perf_counter() - t) * 1000)

    # --- Stage 3: RRF fusion (custom) ---
    t = time.perf_counter()
    fused = reciprocal_rank_fusion(
        dense_results,
        bm25_results,
        k=settings.rrf_k,
        dense_weight=settings.rrf_dense_weight,
        bm25_weight=settings.rrf_bm25_weight,
    )
    trace.fused_candidates = len(fused)
    trace.rrf_scores = [
        explain_fusion(
            c,
            k=settings.rrf_k,
            dense_weight=settings.rrf_dense_weight,
            bm25_weight=settings.rrf_bm25_weight,
        )
        for c in fused[:5]
    ]
    trace.record_stage("rrf_fusion", (time.perf_counter() - t) * 1000)

    # --- Stage 4: Re-ranking ---
    t = time.perf_counter()
    reranked = fused[:req.top_k]   # TODO: Cohere rerank (Phase 4)
    trace.rerank_scores = [c.rerank_score or c.score for c in reranked]
    trace.final_chunks  = len(reranked)
    trace.record_stage("reranking", (time.perf_counter() - t) * 1000)

    # --- Stage 5: Generate ---
    t = time.perf_counter()
    answer = "TODO: LLM generation"  # TODO: wire OpenAI / Anthropic (Phase 4)
    trace.record_stage("generation", (time.perf_counter() - t) * 1000)

    # --- Stage 6: Hallucination guard ---
    t = time.perf_counter()
    guard = run_guard(answer, reranked, req.query)
    trace.confidence        = guard.confidence
    trace.faithfulness      = guard.faithfulness_score
    trace.guard_verdict     = guard.verdict
    trace.refusal_reason    = guard.refusal_reason
    trace.record_stage("guard", (time.perf_counter() - t) * 1000)

    # NOTE: total_latency_ms is recorded before response serialization
    trace.total_latency_ms = round((time.perf_counter() - t_start) * 1000, 2)

    if not guard.passed:
        return QueryResponse(
            answer=None,
            refused=True,
            refusal_reason=guard.refusal_reason,
            citations=[],
            trace=trace.to_dict(),
        )

    citations = [
        {"chunk_id": c.chunk_id, "source": c.source, "text": c.text[:200]}
        for c in reranked
    ]
    trace.citations = [c["source"] for c in citations]

    return QueryResponse(
        answer=answer,
        refused=False,
        refusal_reason=None,
        citations=citations,
        trace=trace.to_dict(),
    )
