"""Run end-to-end RAG generation evaluation with a local Qwen model."""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from rag.evaluation.evaluator import evaluate_case
from rag.generation.qwen_generator import QwenGenerator
from rag.retrieval.retriever import Retriever


DEFAULT_CASES = Path("rag/evaluation/cases.json")
DEFAULT_OUTPUT_DIR = Path("outputs/evaluation")


def run_benchmark(
    cases: list[dict],
    retriever: Retriever,
    generator: QwenGenerator,
    top_k: int = 2,
) -> dict:
    results = []

    for index, case in enumerate(cases, start=1):
        print(f"\n[{index}/{len(cases)}] {case['id']}")
        print(f"Question: {case['question']}")

        retrieved = retriever.retrieve(
            case["question"],
            top_k=top_k,
        )

        print(f"Retrieved sources: {[item['source'] for item in retrieved]}")

        generation = generator.generate(
            question=case["question"],
            contexts=retrieved,
        )

        answer = generation["answer"]
        evaluation = evaluate_case(case, retrieved, answer)

        result = {
            "id": case["id"],
            "question": case["question"],
            "insufficient_evidence": case.get("insufficient_evidence") is True,
            "retrieved": [
                {
                    "rank": item.get("rank"),
                    "source": item.get("source"),
                    "score": item.get("score"),
                }
                for item in retrieved
            ],
            "answer": answer,
            "evaluation": evaluation,
            "generation_metrics": {
                "generated_tokens": generation["generated_tokens"],
                "generation_time_seconds": generation[
                    "generation_time_seconds"
                ],
                "tokens_per_second": generation["tokens_per_second"],
                "peak_vram_gb": generation["peak_vram_gb"],
            },
        }

        results.append(result)

        print(f"Passed: {evaluation['passed']}")
        print(f"Generation time: {generation['generation_time_seconds']:.2f}s")
        print(f"Tokens/sec: {generation['tokens_per_second']:.2f}")

    answerable = [
        item for item in results
        if not item["insufficient_evidence"]
    ]

    insufficient = [
        item for item in results
        if item["insufficient_evidence"]
    ]

    def rate(items, key):
        if not items:
            return 0.0
        return sum(
            item["evaluation"].get(key) is True
            for item in items
        ) / len(items)

    metrics = [
        item["generation_metrics"] for item in results
    ]

    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": os.getenv("MANAR_QWEN_MODEL", "Qwen/Qwen3-8B"),
        "device": str(generator.device),
        "top_k": top_k,
        "total_cases": len(results),
        "passed_cases": sum(
            item["evaluation"]["passed"] for item in results
        ),
        "overall_pass_rate": rate(results, "passed"),
        "answerable_cases": len(answerable),
        "answerable_pass_rate": rate(answerable, "passed"),
        "retrieval_source_hit_rate": rate(
            answerable, "retrieval_source_hit"
        ),
        "answer_terms_match_rate": rate(
            answerable, "answer_terms_match"
        ),
        "citation_validity_rate": rate(
            answerable, "citation_valid"
        ),
        "insufficient_evidence_cases": len(insufficient),
        "abstention_accuracy": rate(insufficient, "abstained"),
        "average_generation_time_seconds": (
            mean(item["generation_time_seconds"] for item in metrics)
            if metrics else 0.0
        ),
        "average_tokens_per_second": (
            mean(item["tokens_per_second"] for item in metrics)
            if metrics else 0.0
        ),
        "maximum_peak_vram_gb": (
            max(item["peak_vram_gb"] for item in metrics)
            if metrics else 0.0
        ),
        "cases": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument(
        "--case-ids",
        type=str,
        default=None,
        help="Comma-separated case IDs to evaluate; omit to run all cases.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON output path.",
    )

    args = parser.parse_args()

    if not args.cases.is_file():
        parser.error(f"Dataset not found: {args.cases}")

    if not 1 <= args.top_k <= 5:
        parser.error("--top-k must be between 1 and 5")

    cases = json.loads(args.cases.read_text(encoding="utf-8"))

    if args.case_ids:
        requested_ids = [
            item.strip()
            for item in args.case_ids.split(",")
            if item.strip()
        ]
        available_ids = {case["id"] for case in cases}
        missing_ids = set(requested_ids) - available_ids

        if missing_ids:
            parser.error(f"Unknown case IDs: {sorted(missing_ids)}")

        cases = [
            case for case in cases
            if case["id"] in requested_ids
        ]

    if not cases:
        parser.error("No evaluation cases selected.")

    print("=" * 65)
    print("LOCAL QWEN RAG GENERATION BENCHMARK")
    print("=" * 65)
    print(f"Cases: {len(cases)}")
    print(f"Top-k: {args.top_k}")

    retriever = Retriever()
    generator = QwenGenerator()

    report = run_benchmark(
        cases=cases,
        retriever=retriever,
        generator=generator,
        top_k=args.top_k,
    )

    output_path = args.output or (
        DEFAULT_OUTPUT_DIR
        / (
            "qwen-rag-eval-"
            + datetime.now().strftime("%Y%m%d-%H%M%S")
            + ".json"
        )
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("BENCHMARK SUMMARY")
    print("=" * 65)
    print(f"Passed: {report['passed_cases']}/{report['total_cases']}")
    print(f"Overall pass rate: {report['overall_pass_rate']:.1%}")
    print(f"Answerable pass rate: {report['answerable_pass_rate']:.1%}")
    print(f"Source hit rate: {report['retrieval_source_hit_rate']:.1%}")
    print(f"Answer terms match: {report['answer_terms_match_rate']:.1%}")
    print(f"Citation validity: {report['citation_validity_rate']:.1%}")
    print(f"Abstention accuracy: {report['abstention_accuracy']:.1%}")
    print(
        "Average generation time: "
        f"{report['average_generation_time_seconds']:.2f}s"
    )
    print(
        "Average tokens/sec: "
        f"{report['average_tokens_per_second']:.2f}"
    )
    print(f"Maximum peak VRAM: {report['maximum_peak_vram_gb']:.2f} GB")
    print(f"\nReport saved to: {output_path}")


if __name__ == "__main__":
    main()
