"""
Per-query trace.
Every decision in the pipeline is captured here.
This is what powers the observability dashboard -
the thing that makes VeriDoc look like a platform, not a chatbot.
"""
import time
import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class StageTimer:
    name: str
    start: float = field(default_factory=time.perf_counter)
    end: float | None = None

    def stop(self) -> float:
        self.end = time.perf_counter()
        return self.latency_ms

    @property
    def latency_ms(self) -> float:
        if self.end is None:
            return 0.0
        return round((self.end - self.start) * 1000, 2)


@dataclass
class QueryTrace:
    trace_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    original_query: str = ""
    rewritten_queries: list[str] = field(default_factory=list)
    hyde_document: str | None = None

    # Retrieval
    dense_candidates: int = 0
    bm25_candidates: int = 0
    fused_candidates: int = 0
    final_chunks: int = 0

    # Scores
    rrf_scores: list[dict] = field(default_factory=list)   # explain_fusion() output
    rerank_scores: list[float] = field(default_factory=list)
    confidence: float = 0.0
    faithfulness: float = 0.0

    # Guard
    guard_verdict: str = ""
    refusal_reason: str | None = None

    # Generation
    token_usage: dict = field(default_factory=dict)
    citations: list[str] = field(default_factory=list)

    # Latency per stage (ms)
    latency: dict[str, float] = field(default_factory=dict)
    # NOTE: recorded before response serialization — excludes final JSON encode time
    total_latency_ms: float = 0.0

    # Metadata
    corpus_size: int = 0
    timestamp: float = field(default_factory=time.time)

    def record_stage(self, stage: str, ms: float) -> None:
        self.latency[stage] = ms

    def to_dict(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "query": self.original_query,
            "rewritten_queries": self.rewritten_queries,
            "hyde_document": self.hyde_document,
            "retrieval": {
                "dense_candidates": self.dense_candidates,
                "bm25_candidates": self.bm25_candidates,
                "fused_candidates": self.fused_candidates,
                "final_chunks": self.final_chunks,
                "rrf_scores": self.rrf_scores[:5],
                "rerank_scores": self.rerank_scores,
            },
            "guard": {
                "confidence": self.confidence,
                "faithfulness": self.faithfulness,
                "verdict": self.guard_verdict,
                "refusal_reason": self.refusal_reason,
            },
            "generation": {
                "token_usage": self.token_usage,
                "citations": self.citations,
            },
            "latency": {
                **self.latency,
                "total_ms": self.total_latency_ms,
            },
            "timestamp": self.timestamp,
        }
