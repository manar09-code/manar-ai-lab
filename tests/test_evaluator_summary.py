import unittest

from agents.evaluation.evaluate_agent_adapter import summarize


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


if __name__ == "__main__":
    unittest.main(verbosity=2)
