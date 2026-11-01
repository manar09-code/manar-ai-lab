import json
import statistics
import time
from pathlib import Path

from agents.core.qwen_agent import QwenAgent
from agents.evaluation.answer_checks import check_answer as check_expected_answer


OUTPUT_FILE = Path("outputs/evaluation/011-agent-evaluation.json")


TEST_CASES = [
    {
        "id": "calculator",
        "question": "What is 17.5% of 842?",
        "expected_tools": ["calculator"],
        "answer_terms": ["147.35"],
    },
    {
        "id": "direct_answer",
        "question": "Explain what a REST API is.",
        "expected_tools": [],
        "answer_terms": ["http", "stateless"],
    },
    {
        "id": "rag_grounded",
        "question": (
            "According to the internal knowledge base, "
            "how does QLoRA reduce GPU memory usage?"
        ),
        "expected_tools": ["rag_search"],
        "answer_terms": ["4-bit", "nf4", "bf16"],
    },
    {
        "id": "rag_unknown",
        "question": (
            "According to the internal knowledge base, "
            "what is the capital of Tunisia?"
        ),
        "expected_tools": ["rag_search"],
        "answer_terms": [],
        "expected_answer_type": "abstention",
    },
    {
        "id": "rag_inference",
        "question": (
            "According to the internal knowledge base, "
            "how should LLM inference performance be measured?"
        ),
        "expected_tools": ["rag_search"],
        "answer_terms": ["latency", "tokens per second", "gpu memory"],
    },
    {
        "id": "multi_step",
        "question": (
            "According to the internal knowledge base, how many bits does "
            "QLoRA use for loading the base model? Then calculate that "
            "number squared."
        ),
        "expected_tools": ["rag_search", "calculator"],
        "answer_terms": ["4", "16"],
    },
]


def check_answer(test_case: dict, answer: str) -> bool:
    return check_expected_answer(
        answer,
        test_case["answer_terms"],
        expected_answer_type=test_case.get("expected_answer_type"),
    )


def main() -> None:
    agent = QwenAgent()
    results = []

    print()
    print("=" * 80)
    print("EXPERIMENT 011: HARDENED TOOL-USING AGENT EVALUATION")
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

        actual_tools = [
            item["tool"]
            for item in result.get("tool_history", [])
        ]

        expected_tools = test["expected_tools"]

        tool_sequence_correct = actual_tools == expected_tools
        answer_check_passed = check_answer(
            test,
            result["answer"],
        )

        record = {
            "id": test["id"],
            "question": test["question"],
            "expected_tools": expected_tools,
            "actual_tools": actual_tools,
            "tool_sequence_correct": tool_sequence_correct,
            "answer_check_passed": answer_check_passed,
            "tool_calls": result["tool_calls"],
            "tool_history": result.get("tool_history"),
            "generation_time_seconds": result["generation_time_seconds"],
            "wall_time_seconds": wall_time,
            "peak_vram_gb": result["peak_vram_gb"],
            "answer": result["answer"],
        }

        results.append(record)

        print(f"Expected tools: {expected_tools}")
        print(f"Actual tools:   {actual_tools}")
        print(
            f"Tool sequence:  "
            f"{'PASS' if tool_sequence_correct else 'FAIL'}"
        )
        print(
            f"Answer check:   "
            f"{'PASS' if answer_check_passed else 'FAIL'}"
        )
        print(f"Tool calls:     {result['tool_calls']}")
        print(
            f"Latency:        "
            f"{result['generation_time_seconds']:.2f}s"
        )
        print(
            f"Peak VRAM:      "
            f"{result['peak_vram_gb']:.2f} GB"
        )
        print(f"Answer:         {result['answer']}")

    sequence_accuracy = (
        sum(r["tool_sequence_correct"] for r in results)
        / len(results)
    )

    answer_accuracy = (
        sum(r["answer_check_passed"] for r in results)
        / len(results)
    )

    latencies = [
        r["generation_time_seconds"]
        for r in results
    ]

    peak_vram = [
        r["peak_vram_gb"]
        for r in results
    ]

    summary = {
        "experiment": "011-hardened-agent",
        "num_tests": len(results),
        "tool_sequence_accuracy": sequence_accuracy,
        "tool_sequence_correct": sum(
            r["tool_sequence_correct"]
            for r in results
        ),
        "answer_checks_passed": sum(
            r["answer_check_passed"]
            for r in results
        ),
        "answer_check_accuracy": answer_accuracy,
        "average_generation_time_seconds": statistics.mean(
            latencies
        ),
        "median_generation_time_seconds": statistics.median(
            latencies
        ),
        "average_peak_vram_gb": statistics.mean(
            peak_vram
        ),
        "max_peak_vram_gb": max(peak_vram),
    }

    output = {
        "summary": summary,
        "tests": results,
    }

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        json.dump(
            output,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print()
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Tests:              {summary['num_tests']}")
    print(
        f"Tool sequence:      "
        f"{summary['tool_sequence_correct']}/{summary['num_tests']} "
        f"({summary['tool_sequence_accuracy'] * 100:.1f}%)"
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
