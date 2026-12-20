"""Offline evaluation of source-grounded multi-step agent tool histories."""

import argparse
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CASES_FILE = ROOT / "agents" / "evaluation" / "agent_tool_use_eval_cases.json"
DEFAULT_INPUT = ROOT / "outputs" / "evaluation" / "013-agent-policy-multistep.json"
DEFAULT_OUTPUT = ROOT / "outputs" / "evaluation" / "015-grounded-counting-evaluation.json"

# Expectations are explicit and traceable to the repository's knowledge-base files.
EXPECTATIONS = {
    "multi_01": {
        "source": "lora_qlora.md",
        "evidence_terms": ["4-bit", "NF4"],
        "count_or_fact": 4,
        "expression": "4 ** 2",
        "result": 16,
    },
    "multi_02": {
        "source": "lora_qlora.md",
        "evidence_terms": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "count_or_fact": 4,
        "expression": "4 * 3",
        "result": 12,
    },
    "multi_03": {
        "source": "llm_inference.md",
        "evidence_terms": [
            "generation latency",
            "generated tokens per second",
            "GPU memory consumption",
        ],
        "count_or_fact": 3,
        "expression": "3 * 4",
        "result": 12,
    },
    "multi_04": {
        "source": "rag_systems.md",
        "evidence_terms": ["recall@k", "precision@k"],
        "count_or_fact": 2,
        "expression": "2 * 7",
        "result": 14,
    },
    "multi_05": {
        "source": "rag_systems.md",
        "evidence_terms": [
            "Factual grounding",
            "Relevance",
            "supported by retrieved context",
        ],
        "count_or_fact": 3,
        "expression": "3 * 5",
        "result": 15,
    },
    "multi_06": {
        "source": "lora_qlora.md",
        "evidence_terms": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "count_or_fact": 4,
        "expression": "4 - 1",
        "result": 3,
    },
    "multi_07": {
        "source": "lora_qlora.md",
        "evidence_terms": ["4-bit", "NF4"],
        "count_or_fact": 4,
        "expression": "4 * 11",
        "result": 44,
    },
    "multi_08": {
        "source": "lora_qlora.md",
        "evidence_terms": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "count_or_fact": 4,
        "expression": "4 ** 2",
        "result": 16,
    },
}


def normalized(text):
    return re.sub(r"\s+", " ", str(text or "")).casefold()


def final_answer_matches(answer, expected_result):
    """Check explicit result claims and common contradictory answer phrasing."""
    number = (
        r"(?<![a-zA-Z0-9.])[-+]?"
        r"\d+(?:\.\d+)?(?![a-zA-Z0-9]|\.\d)"
    )
    claim_pattern = (
        rf"\b(?:final\s+)?(?:answer|result|total)\b\s*"
        rf"(?:(?:is|was|equals?)\s*|[:=]\s*)?({number})"
    )
    claims = re.findall(claim_pattern, answer, flags=re.IGNORECASE)
    expected = float(expected_result)

    if any(float(value) != expected for value in claims):
        return False

    # Catch contradictions like "The result is 15, but actually it's 16."
    # The trailing lookahead avoids mistaking an expression such as "it is
    # 3 times 5" for a conflicting final result.
    contrast_pattern = (
        rf"\b(?:but|however|actually|instead)\b[^.!?\n]{{0,40}}?"
        rf"(?:\bit\s+(?:is|was)\b|\bit['’]s\b)\s*({number})"
        rf"(?=\s*(?:[.!?,;]|$|\b(?:because|which|since|but)\b))"
    )
    contrasts = re.findall(
        contrast_pattern, answer, flags=re.IGNORECASE
    )
    if any(float(value) != expected for value in contrasts):
        return False

    if claims:
        return True

    numbers = re.findall(number, answer)
    return bool(numbers) and float(numbers[-1]) == expected



def evaluate_record(record, expectation):
    history_available = isinstance(record.get("tool_history"), list)
    history = record.get("tool_history", []) if history_available else []
    rag_calls = [item for item in history if item.get("tool") == "rag_search"]
    calc_calls = [item for item in history if item.get("tool") == "calculator"]

    retrieved_results = []
    for call in rag_calls:
        result = call.get("result")
        if isinstance(result, dict):
            retrieved_results.extend(result.get("results", []))

    matching_sources = [
        item for item in retrieved_results
        if Path(str(item.get("source", ""))).name == expectation["source"]
    ]
    source_text = "\n".join(str(item.get("text", "")) for item in matching_sources)
    source_text_normalized = normalized(source_text)

    source_pass = bool(matching_sources) if history_available else None
    evidence_pass = (
        source_pass and all(
            normalized(term) in source_text_normalized
            for term in expectation["evidence_terms"]
        )
        if history_available else None
    )

    successful_calculations = [
        call for call in calc_calls
        if call.get("error") is None
        and isinstance(call.get("result"), (int, float))
    ]
    calc = successful_calculations[-1] if successful_calculations else None

    actual_expression = str((calc or {}).get("arguments", {}).get("expression", ""))
    # Match calculator.calculate(): caret and double-asterisk both
    # represent exponentiation in this project.
    expression_normalized = re.sub(
        r"\s+", "", actual_expression
    ).replace("^", "**")
    expected_expression_normalized = re.sub(
        r"\s+", "", expectation["expression"]
    ).replace("^", "**")
    expression_pass = (
        expression_normalized == expected_expression_normalized
        if calc else (False if history_available else None)
    )
    calculator_result_pass = (
        calc.get("result") == expectation["result"]
        if calc is not None else (False if history_available else None)
    )

    answer = str(record.get("answer", ""))
    final_answer_pass = final_answer_matches(answer, expectation["result"])

    actual_tools = record.get("actual_tools") or [
        item.get("tool") for item in history
    ]
    tool_sequence_pass = actual_tools == ["rag_search", "calculator"]

    checks = {
        "tool_sequence": tool_sequence_pass,
        "source_retrieved": source_pass,
        "supporting_evidence": evidence_pass,
        "calculator_expression": expression_pass,
        "calculator_result": calculator_result_pass,
        "final_answer": final_answer_pass,
    }
    available_checks = sum(value is not None for value in checks.values())
    passed_checks = sum(value is True for value in checks.values())

    return {
        "id": record.get("id", "multi_05"),
        "model_variant": record.get("model_variant", "unknown"),
        "expected_source": expectation["source"],
        "expected_count_or_fact": expectation["count_or_fact"],
        "expected_expression": expectation["expression"],
        "expected_result": expectation["result"],
        "actual_tools": actual_tools,
        "actual_calculator_expression": actual_expression or None,
        "actual_calculator_result": (calc or {}).get("result"),
        "checks": checks,
        "passed_checks": passed_checks,
        "total_checks": available_checks,
        "total_possible_checks": len(checks),
        "unavailable_checks": [
            name for name, value in checks.items() if value is None
        ],
        "grounded_evaluation_status": (
            "evaluable" if history_available
            else "not_evaluable_missing_tool_history"
        ),
        "grounded_success": (
            (
                available_checks == len(checks)
                and passed_checks == len(checks)
            )
            if history_available else None
        ),
        "answer": answer,
    }


def load_records(path):
    data = json.loads(path.read_text(encoding="utf-8"))

    if (
        isinstance(data, dict)
        and "summary_by_variant" in data
        and isinstance(data.get("cases"), list)
    ):
        raise ValueError(
            "Input is an already-scored evaluation report, not raw model "
            "records. Supply raw records containing tool_history."
        )

    # Experiment 013 format: {"base": {"cases": [...]}, "qlora_adapter": {...}}
    if (
        isinstance(data, dict)
        and "base" in data
        and "qlora_adapter" in data
        and all(isinstance(data[name], dict) for name in ("base", "qlora_adapter"))
    ):
        records = []
        for variant_name in ("base", "qlora_adapter"):
            for record in data[variant_name].get("cases", []):
                copy = dict(record)
                copy.setdefault("model_variant", variant_name)
                records.append(copy)
        return records

    # Experiment 013/012 format: {"variants": {"base": {"cases": [...]}, ...}}
    if isinstance(data, dict) and isinstance(data.get("variants"), dict):
        records = []
        for variant_name, variant in data["variants"].items():
            for record in variant.get("cases", []):
                copy = dict(record)
                copy.setdefault("model_variant", variant_name)
                records.append(copy)
        return records

    # Experiment 014 format: a list of result records for one case.
    if isinstance(data, list):
        return data

    # Also support a plain list of case records under a top-level "cases" key.
    if isinstance(data, dict) and isinstance(data.get("cases"), list):
        return data["cases"]

    raise ValueError(f"Unsupported evaluation JSON format: {path}")


def missing_expected_cases_by_variant(records, selected, expected_variants):
    """Report expected case IDs missing from each model variant."""
    missing = {}
    for variant in expected_variants:
        seen_ids = {
            row.get("id")
            for row in records
            if row.get("model_variant", "unknown") == variant
        }
        absent = [
            case_id for case_id in selected
            if case_id not in seen_ids
        ]
        if absent:
            missing[variant] = absent
    return missing


def main():
    parser = argparse.ArgumentParser(
        description="Score saved multi-step agent results without model inference."
    )
    parser.add_argument(
        "--experiment",
        default="015-grounded-counting-evaluation",
        help="Experiment identifier recorded in the output report.",
    )
    parser.add_argument(
        "--input", type=Path, default=DEFAULT_INPUT,
        help="Saved evaluation JSON (defaults to Experiment 013 output).",
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT,
        help="Path for the detailed evaluation report.",
    )
    parser.add_argument(
        "--case", choices=sorted(EXPECTATIONS),
        help="Optionally score just one multi-step case.",
    )
    args = parser.parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(
            f"Input file not found: {args.input}\n"
            "Pass --input with a saved evaluation JSON file."
        )

    records = load_records(args.input)
    benchmark_cases = json.loads(CASES_FILE.read_text(encoding="utf-8"))
    question_to_id = {
        normalized(case["question"]): case["id"]
        for case in benchmark_cases
    }
    for record in records:
        if not record.get("id"):
            record["id"] = question_to_id.get(
                normalized(record.get("question", ""))
            )

    selected = {
        args.case: EXPECTATIONS[args.case]
    } if args.case else EXPECTATIONS

    scored = []
    skipped = []
    for record in records:
        case_id = record.get("id")
        if case_id not in selected:
            continue
        scored.append(evaluate_record(record, selected[case_id]))

    seen_ids = {row["id"] for row in scored}
    for case_id in selected:
        if case_id not in seen_ids:
            skipped.append(case_id)

    input_data = json.loads(args.input.read_text(encoding="utf-8"))
    if (
        isinstance(input_data, dict)
        and "base" in input_data
        and "qlora_adapter" in input_data
        and all(
            isinstance(input_data[name], dict)
            for name in ("base", "qlora_adapter")
        )
    ):
        expected_variants = ("base", "qlora_adapter")
    elif (
        isinstance(input_data, dict)
        and isinstance(input_data.get("variants"), dict)
    ):
        expected_variants = tuple(input_data["variants"].keys())
    else:
        expected_variants = tuple(sorted({
            record.get("model_variant", "unknown")
            for record in records
        }))
        if not expected_variants:
            expected_variants = ("unknown",)

    missing_by_variant = missing_expected_cases_by_variant(
        scored, selected, expected_variants
    )

    by_variant = defaultdict(list)
    for row in scored:
        by_variant[row["model_variant"]].append(row)

    summary = {}
    for variant, rows in sorted(by_variant.items()):
        evaluable_rows = [
            row for row in rows if row["grounded_success"] is not None
        ]
        grounded_successes = sum(
            row["grounded_success"] is True for row in evaluable_rows
        )
        summary[variant] = {
            "cases_scored": len(rows),
            "grounded_cases_evaluable": len(evaluable_rows),
            "grounded_cases_not_evaluable": len(rows) - len(evaluable_rows),
            "grounded_successes": grounded_successes,
            "grounded_success_rate": (
                grounded_successes / len(evaluable_rows)
                if evaluable_rows else None
            ),
            "check_totals": {
                check: {
                    "passed": sum(row["checks"][check] is True for row in rows),
                    "available": sum(row["checks"][check] is not None for row in rows),
                    "unavailable": sum(row["checks"][check] is None for row in rows),
                }
                for check in rows[0]["checks"]
            },
        }

    output = {
        "experiment": args.experiment,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_file": str(args.input),
        "expectations": selected,
        "summary_by_variant": summary,
        "cases": scored,
        "expected_cases_missing_from_input": skipped,
        "expected_cases_missing_from_input_by_variant": missing_by_variant,
        "note": (
            "Grounded success is evaluated only when tool_history is present as a list. "
            "Records without tool_history are marked not evaluable and excluded from "
            "the grounded success-rate denominator. An empty tool_history list is "
            "available history and is evaluated as a failed workflow. These offline "
            "checks do not prove internal reasoning or establish general model quality."
        ),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Input: {args.input}")
    print(f"Scored records: {len(scored)}")
    print(f"Missing expected cases: {', '.join(skipped) if skipped else 'none'}")
    for variant, stats in sorted(summary.items()):
        evaluable = stats["grounded_cases_evaluable"]
        not_evaluable = stats["grounded_cases_not_evaluable"]
        if evaluable:
            print(
                f"{variant}: {stats['grounded_successes']}/{evaluable} "
                f"grounded successes; {not_evaluable} not evaluable"
            )
        else:
            print(
                f"{variant}: no grounded cases evaluable; "
                f"{not_evaluable} not evaluable"
            )
        for check, totals in stats["check_totals"].items():
            print(
                f"  {check}: {totals['passed']}/{totals['available']} passed "
                f"({totals['unavailable']} unavailable)"
            )
    print(f"Report saved to: {args.output}")


if __name__ == "__main__":
    main()
