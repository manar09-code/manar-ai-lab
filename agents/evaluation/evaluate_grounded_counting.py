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
    expression_normalized = re.sub(r"\s+", "", actual_expression)
    expected_expression_normalized = re.sub(
        r"\s+", "", expectation["expression"]
    )
    expression_pass = (
        expression_normalized == expected_expression_normalized
        if calc else (False if history_available else None)
    )
    calculator_result_pass = (
        calc.get("result") == expectation["result"]
        if calc is not None else (False if history_available else None)
    )

    answer = str(record.get("answer", ""))
    expected_result_text = str(expectation["result"])
    final_answer_pass = bool(
        re.search(
            rf"(?<![a-zA-Z0-9.]){re.escape(expected_result_text)}"
            rf"(?![a-zA-Z0-9]|\.\d)",
            answer,
        )
    )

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
        "grounded_success": (
            available_checks == len(checks)
            and passed_checks == len(checks)
        ),
        "answer": answer,
    }


def load_records(path):
    data = json.loads(path.read_text(encoding="utf-8"))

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


def main():
    parser = argparse.ArgumentParser(
        description="Score saved multi-step agent results without model inference."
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

    by_variant = defaultdict(list)
    for row in scored:
        by_variant[row["model_variant"]].append(row)

    summary = {}
    for variant, rows in sorted(by_variant.items()):
        summary[variant] = {
            "cases_scored": len(rows),
            "grounded_successes": sum(row["grounded_success"] for row in rows),
            "grounded_success_rate": (
                sum(row["grounded_success"] for row in rows) / len(rows)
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
        "experiment": "015-grounded-counting-evaluation",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_file": str(args.input),
        "expectations": selected,
        "summary_by_variant": summary,
        "cases": scored,
        "expected_cases_missing_from_input": skipped,
        "note": (
            "Offline checks of saved tool histories, retrieved evidence, calculator "
            "expressions/results, and final answers. Passing these checks does not "
            "prove internal reasoning or establish general model quality."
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
        print(
            f"{variant}: {stats['grounded_successes']}/{stats['cases_scored']} "
            f"grounded successes"
        )
        for check, totals in stats["check_totals"].items():
            print(
                f"  {check}: {totals['passed']}/{totals['available']} passed "
                f"({totals['unavailable']} unavailable)"
            )
    print(f"Report saved to: {args.output}")


if __name__ == "__main__":
    main()
