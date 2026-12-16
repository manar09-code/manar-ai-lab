"""Post-hoc citation audit for saved v6 benchmark results.

This script does not run model inference or modify original benchmark files.
"""

import copy
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from agents.evaluation.citation_checks import (
    check_citations,
    get_retrieved_sources,
)


EVALUATION_DIR = ROOT / "outputs" / "evaluation"

INPUTS = {
    "base": "base-prompt-v6-t4.json",
    "qlora_adapter": "adapter-prompt-v6-t4.json",
}

OUTPUTS = {
    "base": "base-prompt-v6-t4-citation-audited.json",
    "qlora_adapter": "adapter-prompt-v6-t4-citation-audited.json",
}

APPLICABLE_CATEGORIES = {"rag_grounded", "multi_step"}


def audit_variant(variant):
    """Add citation audit fields and recompute citation summaries."""
    audited = copy.deepcopy(variant)
    cases = audited["cases"]

    for case in cases:
        sources = get_retrieved_sources(case.get("tool_history"))
        applicable = (
            case.get("category") in APPLICABLE_CATEGORIES
            and bool(sources)
        )

        case["citation_applicable"] = applicable
        case["citation_check_passed"] = (
            check_citations(case.get("answer", ""), case.get("tool_history"))
            if applicable
            else False
        )
        case["retrieved_sources"] = sources

    applicable_cases = [
        case for case in cases if case["citation_applicable"]
    ]
    passed = sum(
        case["citation_check_passed"] for case in applicable_cases
    )

    summary = audited["summary"]
    summary["citation_checks_applicable"] = len(applicable_cases)
    summary["citation_checks_passed"] = passed
    summary["citation_compliance_rate"] = (
        passed / len(applicable_cases) if applicable_cases else 0.0
    )

    for category, category_data in summary["category_summary"].items():
        category_cases = [
            case for case in cases if case["category"] == category
        ]
        applicable_category_cases = [
            case for case in category_cases if case["citation_applicable"]
        ]

        category_data["citation_checks_applicable"] = len(
            applicable_category_cases
        )
        category_data["citation_checks_passed"] = sum(
            case["citation_check_passed"]
            for case in applicable_category_cases
        )

    return audited


def main():
    audit_timestamp = datetime.now(timezone.utc).isoformat()
    results = {}

    for variant_name, input_name in INPUTS.items():
        input_path = EVALUATION_DIR / input_name
        output_path = EVALUATION_DIR / OUTPUTS[variant_name]

        original = json.loads(input_path.read_text(encoding="utf-8"))
        variant_key = next(iter(original["variants"]))
        audited_variant = audit_variant(original["variants"][variant_key])

        audited_file = copy.deepcopy(original)
        audited_file["variants"][variant_key] = audited_variant
        audited_file["audit_metadata"] = {
            "audit_type": "post_hoc_citation_audit",
            "audited_at_utc": audit_timestamp,
            "citation_rule": (
                "Citation required for rag_grounded and multi_step cases "
                "only when at least one source was successfully retrieved."
            ),
            "model_inference_rerun": False,
            "original_file": input_name,
        }

        output_path.write_text(
            json.dumps(audited_file, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        results[variant_name] = audited_variant["summary"]

        print(f"Created: {output_path.name}")
        print(
            f"  Cases: {audited_variant['summary']['num_cases']}"
        )
        print(
            "  Citation checks: "
            f"{audited_variant['summary']['citation_checks_passed']}/"
            f"{audited_variant['summary']['citation_checks_applicable']}"
        )
        print(
            "  Compliance: "
            f"{audited_variant['summary']['citation_compliance_rate']:.2%}"
        )

    print("\nCitation compliance comparison:")
    print(
        "  Adapter minus base: "
        f"{results['qlora_adapter']['citation_compliance_rate'] - results['base']['citation_compliance_rate']:+.4f}"
    )


if __name__ == "__main__":
    main()
