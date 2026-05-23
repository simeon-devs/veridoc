"""
RAGAS evaluation harness.
Runs offline against a ground-truth eval set.
Produces the metrics table that goes in the README and demo.

Usage:
    python -m app.evaluation.ragas_harness --variant full
    python -m app.evaluation.ragas_harness --ablation   # runs all variants
"""
import argparse
import json
import time
from pathlib import Path
from typing import Any

# RAGAS metrics
from ragas import evaluate
from ragas.metrics import (
    answer_faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from datasets import Dataset


EVAL_DATA_PATH = Path("data/eval/questions.json")
RESULTS_PATH = Path("data/eval/results")

# Ablation variants - each adds one layer on top of the previous
VARIANTS = {
    "baseline_dense":           {"hybrid": False, "rerank": False, "hyde": False},
    "hybrid_rrf":               {"hybrid": True,  "rerank": False, "hyde": False},
    "hybrid_rerank":            {"hybrid": True,  "rerank": True,  "hyde": False},
    "hybrid_rerank_hyde":       {"hybrid": True,  "rerank": True,  "hyde": True},
    "full_pipeline":            {"hybrid": True,  "rerank": True,  "hyde": True,  "guard": True},
}


def load_eval_set() -> list[dict]:
    """Load ground-truth Q&A pairs from data/eval/questions.json"""
    if not EVAL_DATA_PATH.exists():
        # Return sample data so the harness can be tested before real eval set exists
        return [
            {
                "question": "What is the MITRE ATT&CK framework?",
                "ground_truth": "MITRE ATT&CK is a globally-accessible knowledge base of adversary tactics and techniques based on real-world observations.",
            },
            {
                "question": "What is a supply chain attack?",
                "ground_truth": "A supply chain attack targets less-secure elements in the supply network to compromise a final target, often through trusted software vendors.",
            },
        ]
    with open(EVAL_DATA_PATH) as f:
        return json.load(f)


def run_pipeline_variant(
    question: str,
    variant_config: dict,
) -> dict:
    """
    Run a single question through the pipeline with a given variant config.
    Replace this stub with actual pipeline calls.
    """
    # TODO: wire to actual pipeline once ingestion is complete
    return {
        "answer": f"[stub answer for: {question}]",
        "contexts": ["[stub context chunk 1]", "[stub context chunk 2]"],
        "latency_ms": 0.0,
        "token_cost": 0.0,
    }


def evaluate_variant(variant_name: str, config: dict, eval_set: list[dict]) -> dict:
    """Run full RAGAS evaluation for one pipeline variant."""
    print(f"\nEvaluating variant: {variant_name}")

    questions, answers, contexts, ground_truths = [], [], [], []
    latencies, costs = [], []

    for item in eval_set:
        result = run_pipeline_variant(item["question"], config)
        questions.append(item["question"])
        answers.append(result["answer"])
        contexts.append(result["contexts"])
        ground_truths.append(item["ground_truth"])
        latencies.append(result["latency_ms"])
        costs.append(result["token_cost"])

    dataset = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    })

    scores = evaluate(
        dataset,
        metrics=[
            answer_faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        ],
    )

    return {
        "variant": variant_name,
        "config": config,
        "faithfulness":       round(scores["answer_faithfulness"], 4),
        "answer_relevancy":   round(scores["answer_relevancy"], 4),
        "context_precision":  round(scores["context_precision"], 4),
        "context_recall":     round(scores["context_recall"], 4),
        "avg_latency_ms":     round(sum(latencies) / len(latencies), 1) if latencies else 0,
        "avg_token_cost":     round(sum(costs) / len(costs), 6) if costs else 0,
        "n_questions":        len(eval_set),
    }


def print_results_table(results: list[dict]) -> None:
    print("\n" + "=" * 90)
    print(f"{'Variant':<30} {'Faithful':>9} {'Relevancy':>10} {'Precision':>10} {'Recall':>8} {'p95 ms':>8}")
    print("-" * 90)
    for r in results:
        print(
            f"{r['variant']:<30} "
            f"{r['faithfulness']:>9.3f} "
            f"{r['answer_relevancy']:>10.3f} "
            f"{r['context_precision']:>10.3f} "
            f"{r['context_recall']:>8.3f} "
            f"{r['avg_latency_ms']:>8.1f}"
        )
    print("=" * 90)


def main():
    parser = argparse.ArgumentParser(description="VeriDoc RAGAS evaluation harness")
    parser.add_argument("--variant", default="full_pipeline", choices=list(VARIANTS.keys()))
    parser.add_argument("--ablation", action="store_true", help="Run all variants for ablation study")
    args = parser.parse_args()

    eval_set = load_eval_set()
    print(f"Loaded {len(eval_set)} evaluation questions")

    RESULTS_PATH.mkdir(parents=True, exist_ok=True)

    if args.ablation:
        results = []
        for name, config in VARIANTS.items():
            result = evaluate_variant(name, config, eval_set)
            results.append(result)
        print_results_table(results)
        with open(RESULTS_PATH / "ablation.json", "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved to {RESULTS_PATH}/ablation.json")
    else:
        result = evaluate_variant(args.variant, VARIANTS[args.variant], eval_set)
        print_results_table([result])
        with open(RESULTS_PATH / f"{args.variant}.json", "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
