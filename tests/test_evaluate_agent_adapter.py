import unittest

from agents.evaluation.evaluate_agent_adapter import (
    install_generation_trace,
    select_cases,
)


class FakeAgent:
    def __init__(self):
        self.responses = ["tool-call-json", "final-answer"]

    def _generate(self, messages):
        return self.responses.pop(0)


class TestEvaluationCaseSelection(unittest.TestCase):
    def setUp(self):
        self.cases = [
            {"id": "multi_01"},
            {"id": "multi_02"},
            {"id": "multi_03"},
        ]

    def test_selects_exact_case_id(self):
        selected = select_cases(self.cases, case_id="multi_02")

        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["id"], "multi_02")

    def test_unknown_case_id_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "found 0"):
            select_cases(self.cases, case_id="missing")

    def test_duplicate_case_id_is_rejected(self):
        cases = self.cases + [{"id": "multi_02"}]

        with self.assertRaisesRegex(ValueError, "found 2"):
            select_cases(cases, case_id="multi_02")

    def test_limit_still_works(self):
        selected = select_cases(self.cases, limit=2)

        self.assertEqual(
            [case["id"] for case in selected],
            ["multi_01", "multi_02"],
        )


class TestGenerationTrace(unittest.TestCase):
    def test_captures_inputs_and_raw_responses(self):
        agent = FakeAgent()
        trace = install_generation_trace(agent)

        first_messages = [
            {"role": "user", "content": "Original question"}
        ]
        first_response = agent._generate(first_messages)

        first_messages[0]["content"] = "Changed after generation"

        second_messages = [
            {"role": "user", "content": "Tool result"}
        ]
        second_response = agent._generate(second_messages)

        self.assertEqual(first_response, "tool-call-json")
        self.assertEqual(second_response, "final-answer")
        self.assertEqual(len(trace), 2)

        self.assertEqual(trace[0]["generation_index"], 1)
        self.assertEqual(
            trace[0]["messages"][0]["content"],
            "Original question",
        )
        self.assertEqual(trace[0]["response"], "tool-call-json")

        self.assertEqual(trace[1]["generation_index"], 2)
        self.assertEqual(
            trace[1]["messages"][0]["content"],
            "Tool result",
        )
        self.assertEqual(trace[1]["response"], "final-answer")


if __name__ == "__main__":
    unittest.main()
