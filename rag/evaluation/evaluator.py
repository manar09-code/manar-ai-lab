"""Lightweight checks for RAG retrieval and answer evaluation.

These checks are diagnostic proxies, not a semantic proof that an answer is true.
"""

import re
from typing import Any

from agents.evaluation.answer_checks import check_answer, is_abstention


def evaluate_case(
    case: dict[str, Any],
    retrieved: list[dict[str, Any]],
    answer: str,
) -> dict[str, Any]:
    """Evaluate source retrieval, answer terms, citation, and abstention."""
    insufficient = case.get("insufficient_evidence") is True
    expected_sources = case.get("expected_sources", [])
    retrieved_sources = {
        item.get("source")
        for item in retrieved
        if isinstance(item, dict) and isinstance(item.get("source"), str)
    }

    if insufficient:
        abstained = is_abstention(answer)
        return {
            "retrieval_source_hit": None,
            "answer_terms_match": None,
            "citation_valid": None,
            "abstained": abstained,
            "passed": abstained,
        }

    source_hit = any(source in retrieved_sources for source in expected_sources)
    terms_match = check_answer(answer, case.get("expected_terms", []))
    citation_valid = isinstance(answer, str) and any(
        re.search(
            rf"\[\s*source\s*:\s*{re.escape(source)}\s*\]",
            answer,
            re.IGNORECASE,
        )
        for source in retrieved_sources
    )
    passed = source_hit and terms_match and citation_valid

    return {
        "retrieval_source_hit": source_hit,
        "answer_terms_match": terms_match,
        "citation_valid": citation_valid,
        "abstained": None,
        "passed": passed,
    }
