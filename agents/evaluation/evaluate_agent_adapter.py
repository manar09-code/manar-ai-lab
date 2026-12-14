import argparse
import copy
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
    parser.add_argument("--case-id", help="Run one case by exact ID.")
    parser.add_argument(
        "--capture-generation-trace",
        action="store_true",
        help="Save each generation's input messages and raw model response.",
    )
    parser.add_argument(
        "--output", type=Path, default=OUTPUT_FILE,
        help="Path for the evaluation report.",
    )
    parser.add_argument(
        "--experiment",
        default="016-agent-qlora-comparison-corrected",
        help="Experiment identifier recorded in the report.",
    )
    return parser.parse_args()





def select_cases(cases, case_id=None, limit=0):
    if case_id:
        matches = [case for case in cases if case["id"] == case_id]
        if len(matches) != 1:
            raise ValueError(
                f"Expected exactly one case with ID {case_id!r}; "
                f"found {len(matches)}."
            )
        cases = matches

    if limit:
        cases = cases[:limit]

    if not cases:
        raise ValueError("No evaluation cases selected.")

    return cases


def install_generation_trace(agent):
    """Capture exact generation inputs and raw outputs."""
    trace = []
    original_generate = agent._generate

    def traced_generate(messages):
        input_messages = copy.deepcopy(messages)
        response = original_generate(messages)
        trace.append({
            "generation_index": len(trace) + 1,
            "messages": input_messages,
            "response": response,
        })
        return response

    agent._generate = traced_generate
    return trace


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
    capture_generation_trace: bool = False,
) -> dict:
    print("\n" + "=" * 80)
    print(f"EVALUATING: {variant}")
    print("=" * 80)

    agent = QwenAgent(adapter_path=str(adapter_path) if adapter_path else None)
    generation_trace = (
        install_generation_trace(agent)
        if capture_generation_trace else None
    )
    records = []

    for index, case in enumerate(cases, start=1):
        print(f"\n[{index}/{len(cases)}] {case['id']} ({case['category']})")
        trace_start = (
            len(generation_trace) if generation_trace is not None else 0
        )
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
            "tool_calls": result["tool_calls"],
            "tool_history": result.get("tool_history"),
            "generation_time_seconds": round(result["generation_time_seconds"], 4),
            "wall_time_seconds": round(wall_seconds, 4),
            "peak_vram_gb": round(result["peak_vram_gb"], 3),
            "answer": result["answer"],
        }
        if generation_trace is not None:
            record["generation_trace"] = generation_trace[trace_start:]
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

    cases = select_cases(
        cases,
        case_id=args.case_id,
        limit=args.limit,
    )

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
        variants["base"] = run_variant(
            "base", None, cases,
            capture_generation_trace=args.capture_generation_trace,
        )
    if args.mode in {"both", "adapter"}:
        variants["qlora_adapter"] = run_variant(
            "qlora_adapter", args.adapter, cases,
            capture_generation_trace=args.capture_generation_trace,
        )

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
        "experiment": args.experiment,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_model": MODEL_NAME,
        "adapter_path": str(args.adapter),
        "case_file": str(CASES_FILE.relative_to(ROOT)),
        "case_count": len(cases),
        "selected_case_ids": [case["id"] for case in cases],
        "generation_trace_captured": args.capture_generation_trace,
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
