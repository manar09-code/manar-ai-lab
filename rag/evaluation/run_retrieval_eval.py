"""Run the real retriever against the small RAG evaluation dataset.

This is a retrieval-only benchmark. It does not run the LLM or assess whether
generated answers are semantically correct.
"""

import argparse
import json
import math
from pathlib import Path
from typing import Any

from rag.retrieval import retriever as retriever_module
from rag.retrieval.retriever import Retriever


DEFAULT_CASES = Path("rag/evaluation/cases.json")
MAX_TOP_K = 5


def validate_cases(cases: Any) -> None:
    """Validate the structure and required fields of an evaluation dataset."""
    if not isinstance(cases, list):
        raise ValueError("evaluation dataset must be a list")

    seen_ids = set()

    for index, case in enumerate(cases):
        prefix = f"case at index {index}"

        if not isinstance(case, dict):
            raise ValueError(f"{prefix} must be an object")

        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(f"{prefix} must have a non-empty string id")

        if case_id in seen_ids:
            raise ValueError(f"duplicate evaluation case id: {case_id}")
        seen_ids.add(case_id)

        question = case.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"case {case_id}: question must be a non-empty string")

        for field in ("expected_sources", "expected_terms"):
            values = case.get(field)
            if not isinstance(values, list):
                raise ValueError(f"case {case_id}: {field} must be a list")

            if any(
                not isinstance(value, str) or not value.strip()
                for value in values
            ):
                raise ValueError(
                    f"case {case_id}: {field} must contain only non-empty strings"
                )

        if not isinstance(case.get("insufficient_evidence"), bool):
            raise ValueError(
                f"case {case_id}: insufficient_evidence must be a boolean"
            )


def evaluate_retrieval_case(
    case: dict[str, Any],
    retrieved: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate expected-source retrieval and source coverage."""
    expected_sources = list(dict.fromkeys(
        source
        for source in case.get("expected_sources", [])
        if isinstance(source, str)
    ))

    matching_ranks = [
        item["rank"]
        for item in retrieved
        if isinstance(item, dict)
        and isinstance(item.get("source"), str)
        and isinstance(item.get("rank"), int)
        and item["source"] in expected_sources
    ]

    retrieved_sources = {
        item["source"]
        for item in retrieved
        if isinstance(item, dict)
        and isinstance(item.get("source"), str)
    }

    matched_sources = [
        source for source in expected_sources
        if source in retrieved_sources
    ]
    missing_sources = [
        source for source in expected_sources
        if source not in retrieved_sources
    ]

    expected_source_count = len(expected_sources)
    matched_source_count = len(matched_sources)
    source_coverage = (
        matched_source_count / expected_source_count
        if expected_source_count
        else 0.0
    )

    return {
        "source_hit": bool(matching_ranks),
        "first_expected_rank": min(matching_ranks) if matching_ranks else None,
        "expected_source_count": expected_source_count,
        "matched_source_count": matched_source_count,
        "source_coverage": source_coverage,
        "all_expected_sources_found": (
            expected_source_count > 0 and not missing_sources
        ),
        "missing_sources": missing_sources,
    }


def run_benchmark(
    cases: list[dict[str, Any]],
    retriever: Any,
    top_k: int = 3,
    similarity_threshold: float = 0.30,
) -> dict[str, Any]:
    """Run retrieval for every case and summarize answerable-case source hits."""
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"top_k must be an integer between 1 and {MAX_TOP_K}")

    if (
        isinstance(similarity_threshold, bool)
        or not isinstance(similarity_threshold, (int, float))
    ):
        raise ValueError("similarity_threshold must be a finite number")

    try:
        threshold_is_finite = math.isfinite(similarity_threshold)
    except OverflowError:
        threshold_is_finite = False

    if not threshold_is_finite or not -1.0 <= similarity_threshold <= 1.0:
        raise ValueError("similarity_threshold must be finite and between -1.0 and 1.0")

    validate_cases(cases)

    details = []
    answerable = []
    insufficient_evidence_cases = 0
    insufficient_evidence_cases_with_retrieval = 0

    for case in cases:
        retrieved = retriever.retrieve(
            case["question"],
            top_k=top_k,
            similarity_threshold=similarity_threshold,
        )
        insufficient = case.get("insufficient_evidence") is True

        detail = {
            "id": case["id"],
            "question": case["question"],
            "insufficient_evidence": insufficient,
            "retrieved": [
                {
                    "rank": item.get("rank"),
                    "source": item.get("source"),
                    "score": item.get("score"),
                }
                for item in retrieved
                if isinstance(item, dict)
            ],
        }

        if insufficient:
            insufficient_evidence_cases += 1
            returned_results = bool(retrieved)
            insufficient_evidence_cases_with_retrieval += int(returned_results)
            detail["retrieval_returned_results"] = returned_results

        if not insufficient:
            result = evaluate_retrieval_case(case, retrieved)
            detail.update(result)
            answerable.append(result)

        details.append(detail)

    hits = sum(result["source_hit"] for result in answerable)
    expected_source_count = sum(
        result["expected_source_count"] for result in answerable
    )
    matched_expected_sources = sum(
        result["matched_source_count"] for result in answerable
    )
    complete_source_coverage_cases = sum(
        result["all_expected_sources_found"] for result in answerable
    )
    reciprocal_ranks = [
        1 / result["first_expected_rank"]
        if result["first_expected_rank"] is not None
        else 0.0
        for result in answerable
    ]

    insufficient_evidence_retrieval_rate = (
        insufficient_evidence_cases_with_retrieval / insufficient_evidence_cases
        if insufficient_evidence_cases
        else 0.0
    )

    return {
        "top_k": top_k,
        "similarity_threshold": similarity_threshold,
        "keyword_fallback_min_cosine_score": (
            retriever_module.KEYWORD_FALLBACK_MIN_COSINE_SCORE
        ),
        "answerable_cases": len(answerable),
        "insufficient_evidence_cases": insufficient_evidence_cases,
        "insufficient_evidence_cases_with_retrieval": (
            insufficient_evidence_cases_with_retrieval
        ),
        "insufficient_evidence_retrieval_rate": (
            insufficient_evidence_retrieval_rate
        ),
        "source_hits": hits,
        "source_hit_rate": hits / len(answerable) if answerable else 0.0,
        "expected_source_count": expected_source_count,
        "matched_expected_sources": matched_expected_sources,
        "source_coverage_rate": (
            matched_expected_sources / expected_source_count
            if expected_source_count
            else 0.0
        ),
        "complete_source_coverage_cases": complete_source_coverage_cases,
        "complete_source_coverage_rate": (
            complete_source_coverage_cases / len(answerable)
            if answerable
            else 0.0
        ),
        "mean_reciprocal_rank": (
            sum(reciprocal_ranks) / len(reciprocal_ranks)
            if reciprocal_ranks
            else 0.0
        ),
        "cases": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases",
        type=Path,
        default=DEFAULT_CASES,
        help="Path to the JSON evaluation dataset",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help=f"Number of results to retrieve (1-{MAX_TOP_K})",
    )
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=0.30,
        help="Semantic similarity threshold (-1.0 to 1.0)",
    )
    args = parser.parse_args()

    if not args.cases.is_file():
        parser.error(f"evaluation dataset not found: {args.cases}")

    try:
        cases = json.loads(args.cases.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        parser.error(f"invalid evaluation dataset: {exc}")

    try:
        validate_cases(cases)
    except ValueError as exc:
        parser.error(f"invalid evaluation dataset: {exc}")

    report = run_benchmark(
        cases,
        Retriever(),
        top_k=args.top_k,
        similarity_threshold=args.similarity_threshold,
    )

    print("RAG retrieval benchmark")
    print(f"Top-k: {report['top_k']}")
    print(f"Semantic similarity threshold: {report['similarity_threshold']:.2f}")
    print(
        "Keyword fallback cosine floor: "
        f"{report['keyword_fallback_min_cosine_score']:.2f}"
    )
    print(
        f"Expected-source hits: {report['source_hits']}/"
        f"{report['answerable_cases']} "
        f"({report['source_hit_rate']:.1%})"
    )
    print(
        "Expected-source coverage: "
        f"{report['matched_expected_sources']}/"
        f"{report['expected_source_count']} "
        f"({report['source_coverage_rate']:.1%})"
    )
    print(
        "Cases with complete source coverage: "
        f"{report['complete_source_coverage_cases']}/"
        f"{report['answerable_cases']} "
        f"({report['complete_source_coverage_rate']:.1%})"
    )
    print(f"Mean reciprocal rank: {report['mean_reciprocal_rank']:.3f}")
    print(
        "Insufficient-evidence queries returning results: "
        f"{report['insufficient_evidence_cases_with_retrieval']}/"
        f"{report['insufficient_evidence_cases']} "
        f"({report['insufficient_evidence_retrieval_rate']:.1%})"
    )
    print("\nPer-case results:")

    for case in report["cases"]:
        print(f"\n[{case['id']}] {case['question']}")
        if case["insufficient_evidence"]:
            print("  Insufficient-evidence case: retrieval shown for inspection only")
        else:
            rank = case["first_expected_rank"]
            print(f"  Expected source found: {'yes' if case['source_hit'] else 'NO'}")
            print(f"  First expected-source rank: {rank if rank is not None else 'not found'}")
            print(
                "  Source coverage: "
                f"{case['matched_source_count']}/"
                f"{case['expected_source_count']} "
                f"({case['source_coverage']:.1%})"
            )
            if case["missing_sources"]:
                print(f"  Missing sources: {', '.join(case['missing_sources'])}")

        for item in case["retrieved"]:
            score = item["score"]
            score_text = f"{score:.3f}" if isinstance(score, (int, float)) else "n/a"
            print(f"  #{item['rank']} {item['source']} (score={score_text})")


if __name__ == "__main__":
    main()
