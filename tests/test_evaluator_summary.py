import unittest

from agents.evaluation.evaluate_agent_adapter import (
    compare_summaries,
    summarize,
)


def make_record(
    category,
    citation_applicable,
    citation_check_passed,
    tool_sequence_correct=True,
    answer_check_passed=True,
):
    return {
        "category": category,
        "citation_applicable": citation_applicable,
        "citation_check_passed": citation_check_passed,
        "tool_sequence_correct": tool_sequence_correct,
        "answer_check_passed": answer_check_passed,
        "generation_time_seconds": 1.0,
        "peak_vram_gb": 2.0,
    }


class TestEvaluatorSummary(unittest.TestCase):

    def test_calculates_citation_compliance_correctly(self):
        records = [
            make_record("rag_grounded", True, True),
            make_record("rag_grounded", True, False),
            make_record("multi_step", True, True),
            make_record("rag_unknown", False, False),
        ]

        result = summarize("test", records)

        self.assertEqual(result["citation_checks_applicable"], 3)
        self.assertEqual(result["citation_checks_passed"], 2)
        self.assertAlmostEqual(
            result["citation_compliance_rate"], 2 / 3
        )

    def test_category_summary_reports_citation_metrics(self):
        records = [
            make_record("rag_grounded", True, True),
            make_record("rag_grounded", True, False),
            make_record("multi_step", True, True),
        ]

        result = summarize("test", records)
        categories = result["category_summary"]

        self.assertEqual(
            categories["rag_grounded"]["citation_checks_applicable"], 2
        )
        self.assertEqual(
            categories["rag_grounded"]["citation_checks_passed"], 1
        )
        self.assertEqual(
            categories["multi_step"]["citation_checks_applicable"], 1
        )
        self.assertEqual(
            categories["multi_step"]["citation_checks_passed"], 1
        )

    def test_zero_applicable_cases_returns_zero_compliance(self):
        records = [
            make_record("rag_unknown", False, False),
            make_record("direct_answer", False, False),
        ]

        result = summarize("test", records)

        self.assertEqual(result["citation_checks_applicable"], 0)
        self.assertEqual(result["citation_checks_passed"], 0)
        self.assertEqual(result["citation_compliance_rate"], 0.0)


class TestCompareSummaries(unittest.TestCase):

    def setUp(self):
        self.base = {
            "tool_sequence_accuracy": 0.90,
            "answer_check_accuracy": 0.80,
            "citation_compliance_rate": 0.70,
            "joint_success_rate": 0.75,
            "average_latency_seconds": 10.0,
            "max_peak_vram_gb": 7.0,
        }

        self.tuned = {
            "tool_sequence_accuracy": 1.00,
            "answer_check_accuracy": 0.90,
            "citation_compliance_rate": 0.60,
            "joint_success_rate": 0.85,
            "average_latency_seconds": 12.0,
            "max_peak_vram_gb": 7.5,
        }

    def test_calculates_all_metric_deltas(self):
        result = compare_summaries(self.base, self.tuned)

        expected = {
            "tool_sequence_accuracy_delta": 0.10,
            "answer_check_accuracy_delta": 0.10,
            "citation_compliance_rate_delta": -0.10,
            "joint_success_rate_delta": 0.10,
            "average_latency_seconds_delta": 2.0,
            "max_peak_vram_gb_delta": 0.5,
        }

        self.assertEqual(set(result), set(expected))
        for key, value in expected.items():
            self.assertAlmostEqual(result[key], value)

    def test_identical_summaries_produce_zero_deltas(self):
        result = compare_summaries(self.base, self.base)

        for value in result.values():
            self.assertEqual(value, 0.0)

    def test_missing_metric_raises_key_error(self):
        incomplete = dict(self.tuned)
        del incomplete["citation_compliance_rate"]

        with self.assertRaises(KeyError):
            compare_summaries(self.base, incomplete)


if __name__ == "__main__":
    unittest.main(verbosity=2)
