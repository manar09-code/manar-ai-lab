import json
import statistics
import time
from pathlib import Path

from agents.core.qwen_agent import QwenAgent


OUTPUT_FILE = Path("outputs/evaluation/008-agent-evaluation.json")


TEST_CASES = [
    {
        "id": "calculator",
        "question": "What is 17.5% of 842?",
        "expected_tool": "calculator",
    },
    {
        "id": "direct_answer",
        "question": "Explain what a REST API is.",
        "expected_tool": None,
    },
    {
        "id": "rag_grounded",
        "question": (
            "According to the internal knowledge base, "
            "how does QLoRA reduce GPU memory usage?"
        ),
        "expected_tool": "rag_search",
    },
    {
        "id": "rag_unknown",
        "question": (
            "According to the internal knowledge base, "
            "what optimizer was used during Qwen3 training?"
        ),
        "expected_tool": "rag_search",
    },
    {
        "id": "rag_inference",
        "question": (
            "According to the internal knowledge base, "
            "how should LLM inference performance be measured?"
        ),
        "expected_tool": "rag_search",
    },
]


def check_answer(test_id: str, answer: str) -> bool:
    answer_lower = answer.lower()

    checks = {
        "calculator": [
            "147.35",
        ],
        "direct_answer": [
            "http",
            "stateless",
        ],
        "rag_grounded": [
            "4-bit",
            "nf4",
        ],
        "rag_unknown": [
            "not",
            "mention",
        ],
        "rag_inference": [
            "latency",
            "tokens per second",
            "gpu memory",
        ],
    }

    required = checks[test_id]

    if test_id == "rag_grounded":
        return (
            all(term.lower() in answer_lower for term in required)
            and ("bf16" in answer_lower or "bfloat16" in answer_lower)
        )

    return all(term.lower() in answer_lower for term in required)



def main() -> None:
    agent = QwenAgent()

    results = []

    print()
    print("=" * 80)
    print("EXPERIMENT 008: TOOL-USING AGENT EVALUATION")
    print("=" * 80)

    for test in TEST_CASES:
        print()
        print("-" * 80)
        print(f"TEST: {test['id']}")
        print(f"QUESTION: {test['question']}")
        print("-" * 80)

        start = time.perf_counter()
        result = agent.run(test["question"])
        wall_time = time.perf_counter() - start

        actual_tool = result["tool_used"]
        expected_tool = test["expected_tool"]

        tool_selection_correct = actual_tool == expected_tool
        answer_check_passed = check_answer(test["id"], result["answer"])

        record = {
            "id": test["id"],
            "question": test["question"],
            "expected_tool": expected_tool,
            "actual_tool": actual_tool,
            "tool_selection_correct": tool_selection_correct,
            "answer_check_passed": answer_check_passed,
            "tool_calls": result["tool_calls"],
            "tool_arguments": result.get("tool_arguments"),
            "tool_result": result.get("tool_result"),
            "generation_time_seconds": result["generation_time_seconds"],
            "wall_time_seconds": wall_time,
            "peak_vram_gb": result["peak_vram_gb"],
            "answer": result["answer"],
        }

        results.append(record)

        print(f"Expected tool: {expected_tool}")
        print(f"Actual tool:   {actual_tool}")
        print(f"Selection:     {'PASS' if tool_selection_correct else 'FAIL'}")
        print(f"Answer check:  {'PASS' if answer_check_passed else 'FAIL'}")
        print(f"Tool calls:    {result['tool_calls']}")
        print(f"Latency:       {result['generation_time_seconds']:.2f}s")
        print(f"Peak VRAM:     {result['peak_vram_gb']:.2f} GB")
        print(f"Answer:        {result['answer']}")

    selection_accuracy = (
        sum(r["tool_selection_correct"] for r in results) / len(results)
    )

    answer_accuracy = (
        sum(r["answer_check_passed"] for r in results) / len(results)
    )

    latencies = [r["generation_time_seconds"] for r in results]
    peak_vram = [r["peak_vram_gb"] for r in results]

    summary = {
        "experiment": "008-agent-tools",
        "num_tests": len(results),
        "tool_selection_accuracy": selection_accuracy,
        "tool_selection_correct": sum(
            r["tool_selection_correct"] for r in results
        ),
        "answer_checks_passed": sum(
            r["answer_check_passed"] for r in results
        ),
        "answer_check_accuracy": answer_accuracy,
        "average_generation_time_seconds": statistics.mean(latencies),
        "median_generation_time_seconds": statistics.median(latencies),
        "max_peak_vram_gb": max(peak_vram),
        "average_peak_vram_gb": statistics.mean(peak_vram),
    }

    output = {
        "summary": summary,
        "tests": results,
    }

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print()
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Tests:              {summary['num_tests']}")
    print(
        f"Tool selection:     "
        f"{summary['tool_selection_correct']}/{summary['num_tests']} "
        f"({summary['tool_selection_accuracy'] * 100:.1f}%)"
    )
    print(
        f"Answer checks:      "
        f"{summary['answer_checks_passed']}/{summary['num_tests']} "
        f"({summary['answer_check_accuracy'] * 100:.1f}%)"
    )
    print(
        f"Average latency:    "
        f"{summary['average_generation_time_seconds']:.2f}s"
    )
    print(
        f"Median latency:     "
        f"{summary['median_generation_time_seconds']:.2f}s"
    )
    print(
        f"Average peak VRAM:  "
        f"{summary['average_peak_vram_gb']:.2f} GB"
    )
    print(
        f"Maximum peak VRAM:  "
        f"{summary['max_peak_vram_gb']:.2f} GB"
    )
    print()
    print(f"Saved results to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
