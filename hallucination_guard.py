"""
Hallucination guard.
Two-layer check before any answer reaches the user:
    1. Faithfulness - is the answer grounded in retrieved context?
    2. Confidence - is retrieval score high enough to trust?
Refuses if either check fails.
"""
import re
from dataclasses import dataclass
from enum import Enum

from app.core.config import get_settings

settings = get_settings()


class GuardVerdict(str, Enum):
    PASS = "pass"
    REFUSE_LOW_CONFIDENCE = "refuse_low_confidence"
    REFUSE_UNFAITHFUL = "refuse_unfaithful"
    REFUSE_NO_CONTEXT = "refuse_no_context"


@dataclass
class GuardResult:
    verdict: GuardVerdict
    confidence: float
    faithfulness_score: float
    grounded_spans: list[str]
    refusal_reason: str | None = None

    @property
    def passed(self) -> bool:
        return self.verdict == GuardVerdict.PASS


def check_confidence(chunks: list, threshold: float | None = None) -> float:
    """
    Compute aggregate retrieval confidence from top reranked chunks.
    Uses weighted average of rerank scores (or RRF scores as fallback).
    """
    if not chunks:
        return 0.0
    threshold = threshold or settings.min_confidence
    scores = [
        c.rerank_score if c.rerank_score is not None else c.score
        for c in chunks[:3]
    ]
    weights = [0.5, 0.3, 0.2][: len(scores)]
    return round(sum(s * w for s, w in zip(scores, weights)), 4)


def check_faithfulness(answer: str, context_chunks: list) -> tuple[float, list[str]]:
    """
    Lightweight faithfulness check using substring span matching.
    For production: swap with vectara/hallucination_evaluation_model via HuggingFace.

    Returns:
        faithfulness_score: 0.0–1.0
        grounded_spans: sentence fragments from answer found in context
    """
    if not context_chunks:
        return 0.0, []

    context_text = " ".join(c.text.lower() for c in context_chunks)
    sentences = [s.strip() for s in re.split(r"[.!?]", answer) if len(s.strip()) > 20]

    if not sentences:
        return 1.0, []

    grounded = []
    for sentence in sentences:
        # Check if key noun phrases (4+ word windows) appear in context
        words = sentence.lower().split()
        windows = [" ".join(words[i : i + 4]) for i in range(len(words) - 3)]
        if any(w in context_text for w in windows):
            grounded.append(sentence)

    score = len(grounded) / len(sentences) if sentences else 1.0
    return round(score, 4), grounded


def run_guard(
    answer: str,
    context_chunks: list,
    query: str = "",
) -> GuardResult:
    """
    Main guard entrypoint. Run after retrieval + generation.
    Returns GuardResult - caller decides whether to surface answer or refusal.
    """
    if not context_chunks:
        return GuardResult(
            verdict=GuardVerdict.REFUSE_NO_CONTEXT,
            confidence=0.0,
            faithfulness_score=0.0,
            grounded_spans=[],
            refusal_reason="No relevant documents found in the knowledge base.",
        )

    confidence = check_confidence(context_chunks)
    faithfulness, grounded_spans = check_faithfulness(answer, context_chunks)

    if confidence < settings.min_confidence:
        return GuardResult(
            verdict=GuardVerdict.REFUSE_LOW_CONFIDENCE,
            confidence=confidence,
            faithfulness_score=faithfulness,
            grounded_spans=grounded_spans,
            refusal_reason=(
                f"Retrieval confidence ({confidence:.0%}) is below threshold "
                f"({settings.min_confidence:.0%}). Cannot provide a reliable answer."
            ),
        )

    if faithfulness < 0.5:
        return GuardResult(
            verdict=GuardVerdict.REFUSE_UNFAITHFUL,
            confidence=confidence,
            faithfulness_score=faithfulness,
            grounded_spans=grounded_spans,
            refusal_reason=(
                "Generated answer could not be sufficiently grounded in "
                "retrieved documents. Refusing to avoid hallucination."
            ),
        )

    return GuardResult(
        verdict=GuardVerdict.PASS,
        confidence=confidence,
        faithfulness_score=faithfulness,
        grounded_spans=grounded_spans,
    )
