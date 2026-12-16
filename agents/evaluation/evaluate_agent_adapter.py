import argparse
import gc
import json
import statistics
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import torch

from agents.core.qwen_agent import MODEL_NAME, QwenAgent
from agents.evaluation.answer_checks import check_answer
from agents.evaluation.citation_checks import (
    check_citations,
    get_retrieved_sources,
)


ROOT = Path(__file__).resolve().parents[2]
CASES_FILE = ROOT / "agents" / "evaluation" / "agent_tool_use_eval_cases.json"
DEFAULT_ADAPTER = ROOT / "outputs" / "qwen3-8b-agent-qlora"
OUTPUT_FILE = ROOT / "outputs" / "evaluation" / "016-agent-qlora-comparison-corrected.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare the base Qwen3 agent with the QLoRA tool-use adapter."
    )
    parser.add_argument(
        "--adapter",
        type=Path,
        default=DEFAULT_ADAPTER,
        help="Directory containing the trained PEFT adapter.",
    )
    parser.add_argument(
        "--mode",
        choices=("both", "base", "adapter"),
        default="both",
        help="Evaluate both models sequentially, or only one of them.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional case limit for a quick smoke evaluation; 0 means all cases.",
    )
    parser.add_argument(
        "--case-id",
        type=str,
        default=None,
        help="Evaluate only the case with this exact ID.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "evaluation" / "agent-qlora-smoke-t4.json",
        help="Path for the evaluation results JSON.",
    )
    return parser.parse_args()




def summarize(name: str, records: list[dict]) -> dict:
    by_category = defaultdict(list)
    for record in records:
        by_category[record["category"]].append(record)

    latencies = [row["generation_time_seconds"] for row in records]
    vram_values = [row["peak_vram_gb"] for row in records]

    category_summary = {}
    for category, items in sorted(by_category.items()):
        category_summary[category] = {
            "cases": len(items),
            "tool_sequence_correct": sum(x["tool_sequence_correct"] for x in items),
            "answer_checks_passed": sum(x["answer_check_passed"] for x in items),
            "both_passed": sum(x["tool_sequence_correct"] and x["answer_check_passed"] for x in items),
            "citation_checks_applicable": sum(x["citation_applicable"] for x in items),
            "citation_checks_passed": sum(
                x["citation_check_passed"] for x in items if x["citation_applicable"]
            ),
        }

    return {
        "model_variant": name,
        "num_cases": len(records),
        "tool_sequence_correct": sum(row["tool_sequence_correct"] for row in records),
        "tool_sequence_accuracy": (
            sum(row["tool_sequence_correct"] for row in records) / len(records)
            if records else 0.0
        ),
        "answer_checks_passed": sum(row["answer_check_passed"] for row in records),
        "citation_checks_applicable": sum(
            row["citation_applicable"] for row in records
        ),
        "citation_checks_passed": sum(
            row["citation_check_passed"]
            for row in records if row["citation_applicable"]
        ),
        "citation_compliance_rate": (
            sum(
                row["citation_check_passed"]
                for row in records if row["citation_applicable"]
            )
            / sum(row["citation_applicable"] for row in records)
            if any(row["citation_applicable"] for row in records)
            else 0.0
        ),
        "answer_check_accuracy": (
            sum(row["answer_check_passed"] for row in records) / len(records)
            if records else 0.0
        ),
        "joint_successes": sum(
            row["tool_sequence_correct"] and row["answer_check_passed"]
            for row in records
        ),
        "joint_success_rate": (
            sum(row["tool_sequence_correct"] and row["answer_check_passed"] for row in records)
            / len(records)
            if records else 0.0
        ),
        "average_latency_seconds": statistics.mean(latencies) if latencies else 0.0,
        "median_latency_seconds": statistics.median(latencies) if latencies else 0.0,
        "max_peak_vram_gb": max(vram_values) if vram_values else 0.0,
        "category_summary": category_summary,
    }


def run_variant(
    variant: str,
    adapter_path: Path | None,
    cases: list[dict],
) -> dict:
    print("\n" + "=" * 80)
    print(f"EVALUATING: {variant}")
    print("=" * 80)

    agent = QwenAgent(
        adapter_path=str(adapter_path) if adapter_path else None,
        quantized=True,
    )
    records = []

    for index, case in enumerate(cases, start=1):
        print(f"\n[{index}/{len(cases)}] {case['id']} ({case['category']})")
        start = time.perf_counter()
        result = agent.run(case["question"], max_tool_calls=3)
        wall_seconds = time.perf_counter() - start

        actual_tools = [
            item["tool"]
            for item in result.get("tool_history", [])
        ]
        expected_tools = case["expected_tools"]
        sequence_ok = actual_tools == expected_tools
        answer_ok = check_answer(
            result["answer"],
            case["answer_terms"],
            expected_answer_type=case.get("expected_answer_type"),
        )
        tool_history = result.get("tool_history") or []
        citation_applicable = (
            case.get("category") in {"rag_grounded", "multi_step"}
            and bool(get_retrieved_sources(tool_history))
        )
        citation_ok = (
            check_citations(result["answer"], tool_history)
            if citation_applicable
            else False
        )

        record = {
            "id": case["id"],
            "category": case["category"],
            "question": case["question"],
            "expected_tools": expected_tools,
            "actual_tools": actual_tools,
            "tool_sequence_correct": sequence_ok,
            "answer_terms": case["answer_terms"],
            "expected_answer_type": case.get("expected_answer_type"),
            "answer_check_passed": answer_ok,
            "citation_applicable": citation_applicable,
            "citation_check_passed": citation_ok,
            "tool_calls": result["tool_calls"],
            "tool_history": tool_history,
            "generation_time_seconds": round(result["generation_time_seconds"], 4),
            "wall_time_seconds": round(wall_seconds, 4),
            "peak_vram_gb": round(result["peak_vram_gb"], 3),
            "answer": result["answer"],
        }
        records.append(record)

        print(
            f"Tools: {actual_tools} | sequence={'PASS' if sequence_ok else 'FAIL'} "
            f"| answer={'PASS' if answer_ok else 'FAIL'} "
            f"| latency={record['generation_time_seconds']:.2f}s"
        )

    summary = summarize(variant, records)
    print("\nSUMMARY:", json.dumps(summary, indent=2))

    del agent
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    return {"summary": summary, "cases": records}


def main() -> None:
    args = parse_args()

    if args.limit < 0:
        raise ValueError("--limit must be zero or a positive integer")
    if not CASES_FILE.is_file():
        raise FileNotFoundError(f"Evaluation cases not found: {CASES_FILE}")

    with CASES_FILE.open("r", encoding="utf-8") as stream:
        cases = json.load(stream)

    if args.case_id:
        cases = [case for case in cases if case["id"] == args.case_id]
        if not cases:
            raise ValueError(f"Evaluation case not found: {args.case_id}")

    if args.limit:
        cases = cases[:args.limit]
    if not cases:
        raise ValueError("No evaluation cases selected")

    if args.mode in {"both", "adapter"}:
        adapter_config = args.adapter / "adapter_config.json"
        if not adapter_config.is_file():
            raise FileNotFoundError(
                f"Adapter not found at {args.adapter}. Run QLoRA training first."
            )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Start the L40S before evaluating.")

    variants = {}
    if args.mode in {"both", "base"}:
        variants["base"] = run_variant("base", None, cases)
    if args.mode in {"both", "adapter"}:
        variants["qlora_adapter"] = run_variant("qlora_adapter", args.adapter, cases)

    comparison = {}
    if "base" in variants and "qlora_adapter" in variants:
        base = variants["base"]["summary"]
        tuned = variants["qlora_adapter"]["summary"]
        comparison = {
            "tool_sequence_accuracy_delta": (
                tuned["tool_sequence_accuracy"] - base["tool_sequence_accuracy"]
            ),
            "answer_check_accuracy_delta": (
                tuned["answer_check_accuracy"] - base["answer_check_accuracy"]
            ),
            "citation_compliance_rate_delta": (
                tuned["citation_compliance_rate"] - base["citation_compliance_rate"]
            ),
            "joint_success_rate_delta": (
                tuned["joint_success_rate"] - base["joint_success_rate"]
            ),
            "average_latency_seconds_delta": (
                tuned["average_latency_seconds"] - base["average_latency_seconds"]
            ),
            "max_peak_vram_gb_delta": (
                tuned["max_peak_vram_gb"] - base["max_peak_vram_gb"]
            ),
        }

    output = {
        "experiment": "016-agent-qlora-comparison-corrected",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_model": MODEL_NAME,
        "adapter_path": str(args.adapter),
        "case_file": str(CASES_FILE.relative_to(ROOT)),
        "case_count": len(cases),
        "note": (
            "Heuristic answer checks are not a semantic benchmark. Interpret results on this "
            "small held-out suite only; report regressions as well as improvements."
        ),
        "comparison": comparison,
        "variants": variants,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
