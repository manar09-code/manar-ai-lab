import json
import tempfile
import unittest
from pathlib import Path

from agents.evaluation.evaluate_grounded_counting import (
    EXPECTATIONS,
    evaluate_record,
    load_records,
    missing_expected_cases_by_variant,
)


def make_record(
    case_id="multi_05",
    source="rag_systems.md",
    text=(
        "Generation quality can be evaluated using these three criteria: "
        "1. Factual grounding. 2. Relevance. "
        "3. Whether the answer is supported by retrieved context."
    ),
    expression="3 * 5",
    result=15,
    answer="The count is 3. The result is 15.",
):
    return {
        "id": case_id,
        "model_variant": "test",
        "actual_tools": ["rag_search", "calculator"],
        "answer": answer,
        "tool_history": [
            {
                "tool": "rag_search",
                "arguments": {"query": "criteria"},
                "result": {
                    "found": True,
                    "results": [
                        {"source": source, "text": text, "rank": 1}
                    ],
                },
                "error": None,
            },
            {
                "tool": "calculator",
                "arguments": {"expression": expression},
                "result": result,
                "error": None,
            },
        ],
    }


class GroundedCountingEvaluationTests(unittest.TestCase):
    def test_correct_grounded_counting_record_passes(self):
        scored = evaluate_record(make_record(), EXPECTATIONS["multi_05"])
        self.assertTrue(scored["grounded_success"])
        self.assertTrue(all(scored["checks"].values()))

    def test_multi_02_correct_projection_count_passes(self):
        source_text = Path("rag/data/lora_qlora.md").read_text(
            encoding="utf-8"
        )
        record = make_record(
            case_id="multi_02",
            source="lora_qlora.md",
            text=source_text,
            expression="4 * 3",
            result=12,
            answer=(
                "The four projection modules are q_proj, k_proj, "
                "v_proj, and o_proj. The result is 12."
            ),
        )

        scored = evaluate_record(record, EXPECTATIONS["multi_02"])

        self.assertTrue(scored["grounded_success"])
        self.assertTrue(all(scored["checks"].values()))
        self.assertEqual(scored["actual_calculator_expression"], "4 * 3")
        self.assertEqual(scored["actual_calculator_result"], 12)

    def test_multi_02_missing_projection_module_fails_evidence(self):
        source_text = Path("rag/data/lora_qlora.md").read_text(
            encoding="utf-8"
        ).replace("o_proj", "missing_module")

        record = make_record(
            case_id="multi_02",
            source="lora_qlora.md",
            text=source_text,
            expression="4 * 3",
            result=12,
            answer="The result is 12.",
        )

        scored = evaluate_record(record, EXPECTATIONS["multi_02"])

        self.assertFalse(scored["checks"]["supporting_evidence"])
        self.assertFalse(scored["grounded_success"])

    def test_wrong_source_fails_evidence_checks(self):
        scored = evaluate_record(
            make_record(source="lora_qlora.md"),
            EXPECTATIONS["multi_05"],
        )
        self.assertFalse(scored["checks"]["source_retrieved"])
        self.assertFalse(scored["checks"]["supporting_evidence"])
        self.assertFalse(scored["grounded_success"])

    def test_caret_exponent_matches_double_asterisk(self):
        record = make_record(
            case_id="multi_01",
            source="lora_qlora.md",
            text=(
                "QLoRA uses 4-bit quantization with NF4."
            ),
            expression="4^2",
            result=16,
            answer="The final answer is 16.",
        )

        scored = evaluate_record(record, EXPECTATIONS["multi_01"])

        self.assertTrue(scored["checks"]["calculator_expression"])
        self.assertTrue(scored["checks"]["calculator_result"])

    def test_double_asterisk_matches_caret_exponent(self):
        expectation = dict(EXPECTATIONS["multi_01"])
        expectation["expression"] = "4^2"

        record = make_record(
            case_id="multi_01",
            source="lora_qlora.md",
            text="QLoRA uses 4-bit quantization with NF4.",
            expression="4 ** 2",
            result=16,
            answer="The final answer is 16.",
        )

        scored = evaluate_record(record, expectation)

        self.assertTrue(scored["checks"]["calculator_expression"])

    def test_wrong_calculator_expression_fails(self):
        scored = evaluate_record(
            make_record(expression="2 * 5"),
            EXPECTATIONS["multi_05"],
        )
        self.assertFalse(scored["checks"]["calculator_expression"])
        self.assertFalse(scored["grounded_success"])

    def test_wrong_calculator_result_fails(self):
        scored = evaluate_record(
            make_record(result=10, answer="The result is 10."),
            EXPECTATIONS["multi_05"],
        )
        self.assertFalse(scored["checks"]["calculator_result"])
        self.assertFalse(scored["checks"]["final_answer"])
        self.assertFalse(scored["grounded_success"])

    def test_missing_calculator_call_fails(self):
        record = make_record()
        record["tool_history"] = record["tool_history"][:1]
        record["actual_tools"] = ["rag_search"]
        scored = evaluate_record(record, EXPECTATIONS["multi_05"])
        self.assertFalse(scored["checks"]["calculator_expression"])
        self.assertFalse(scored["checks"]["calculator_result"])
        self.assertEqual(scored["grounded_evaluation_status"], "evaluable")
        self.assertFalse(scored["grounded_success"])

    def test_final_number_match_does_not_accept_15_inside_150(self):
        scored = evaluate_record(
            make_record(answer="The final result is 150."),
            EXPECTATIONS["multi_05"],
        )
        self.assertFalse(scored["checks"]["final_answer"])

    def test_contradictory_final_result_fails(self):
        scored = evaluate_record(
            make_record(
                answer="The result is 15, but the correct final result is 16."
            ),
            EXPECTATIONS["multi_05"],
        )
        self.assertFalse(scored["checks"]["final_answer"])
        self.assertFalse(scored["grounded_success"])

    def test_contradiction_fails_even_when_expected_result_comes_last(self):
        scored = evaluate_record(
            make_record(
                answer="The correct final result is 16, but the result is 15."
            ),
            EXPECTATIONS["multi_05"],
        )
        self.assertFalse(scored["checks"]["final_answer"])
        self.assertFalse(scored["grounded_success"])

    def test_result_passes_when_calculation_follows_it(self):
        scored = evaluate_record(
            make_record(answer="The result is 15, calculated from 3 * 5."),
            EXPECTATIONS["multi_05"],
        )
        self.assertTrue(scored["checks"]["final_answer"])

    def test_unlabelled_contradiction_after_result_fails(self):
        scored = evaluate_record(
            make_record(answer="The result is 15, but actually it's 16."),
            EXPECTATIONS["multi_05"],
        )
        self.assertFalse(scored["checks"]["final_answer"])
        self.assertFalse(scored["grounded_success"])

    def test_correct_result_can_rule_out_wrong_number(self):
        scored = evaluate_record(
            make_record(answer="The result is 15, not 16."),
            EXPECTATIONS["multi_05"],
        )
        self.assertTrue(scored["checks"]["final_answer"])

    def test_missing_case_is_reported_for_each_model_variant(self):
        records = [
            {"id": "multi_05", "model_variant": "base"},
            {"id": "multi_01", "model_variant": "qlora_adapter"},
        ]
        missing = missing_expected_cases_by_variant(
            records,
            {"multi_05": EXPECTATIONS["multi_05"]},
            ("base", "qlora_adapter"),
        )
        self.assertEqual(missing, {"qlora_adapter": ["multi_05"]})

    def test_missing_tool_history_is_reported_as_unavailable(self):
        record = make_record()
        del record["tool_history"]

        scored = evaluate_record(record, EXPECTATIONS["multi_05"])

        self.assertIsNone(scored["checks"]["source_retrieved"])
        self.assertIsNone(scored["checks"]["supporting_evidence"])
        self.assertIsNone(scored["checks"]["calculator_expression"])
        self.assertIsNone(scored["checks"]["calculator_result"])
        self.assertIn("source_retrieved", scored["unavailable_checks"])
        self.assertIsNone(scored["grounded_success"])
        self.assertEqual(
            scored["grounded_evaluation_status"],
            "not_evaluable_missing_tool_history",
        )

    def test_empty_tool_history_is_not_a_grounded_success(self):
        record = make_record()
        record["tool_history"] = []
        record["actual_tools"] = []

        scored = evaluate_record(record, EXPECTATIONS["multi_05"])

        self.assertFalse(scored["checks"]["tool_sequence"])
        self.assertFalse(scored["checks"]["source_retrieved"])
        self.assertFalse(scored["checks"]["calculator_expression"])
        self.assertFalse(scored["checks"]["calculator_result"])
        self.assertEqual(scored["grounded_evaluation_status"], "evaluable")
        self.assertFalse(scored["grounded_success"])


    def test_scored_report_is_rejected_as_input(self):
        report = {"summary_by_variant": {}, "cases": []}

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scored-report.json"
            path.write_text(json.dumps(report), encoding="utf-8")

            with self.assertRaisesRegex(
                ValueError, "already-scored evaluation report"
            ):
                load_records(path)

if __name__ == "__main__":
    unittest.main()
