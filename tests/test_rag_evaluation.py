import json
import unittest
from pathlib import Path

from rag.evaluation.evaluator import evaluate_case


DATASET_PATH = Path("rag/evaluation/cases.json")


class TestRagEvaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
        cls.by_id = {case["id"]: case for case in cls.cases}

    def test_dataset_has_answerable_and_insufficient_evidence_cases(self):
        self.assertGreaterEqual(len(self.cases), 4)
        self.assertTrue(any(case["insufficient_evidence"] for case in self.cases))
        self.assertTrue(any(not case["insufficient_evidence"] for case in self.cases))

    def test_answerable_case_requires_expected_source_terms_and_valid_citation(self):
        case = self.by_id["qlora-memory"]
        retrieved = [{"source": "lora_qlora.md", "text": "QLoRA uses quantization and 4-bit NF4 to reduce GPU memory."}]
        answer = (
            "QLoRA combines quantization with 4-bit NF4 and can reduce GPU memory. "
            "[Source: lora_qlora.md]"
        )

        result = evaluate_case(case, retrieved, answer)

        self.assertTrue(result["retrieval_source_hit"])
        self.assertTrue(result["answer_terms_match"])
        self.assertTrue(result["citation_valid"])
        self.assertTrue(result["passed"])

    def test_missing_expected_source_fails_even_when_terms_match(self):
        case = self.by_id["qlora-memory"]
        retrieved = [{"source": "unrelated.md", "text": "quantization 4-bit NF4 GPU memory"}]
        answer = "Quantization and 4-bit NF4 reduce GPU memory. [Source: unrelated.md]"

        result = evaluate_case(case, retrieved, answer)

        self.assertFalse(result["retrieval_source_hit"])
        self.assertFalse(result["passed"])

    def test_citation_must_name_a_retrieved_source(self):
        case = self.by_id["inference-metrics"]
        retrieved = [{"source": "llm_inference.md"}]
        answer = (
            "Metrics include generation latency, tokens per second, and GPU memory. "
            "[Source: made-up.md]"
        )

        result = evaluate_case(case, retrieved, answer)

        self.assertTrue(result["retrieval_source_hit"])
        self.assertTrue(result["answer_terms_match"])
        self.assertFalse(result["citation_valid"])
        self.assertFalse(result["passed"])

    def test_insufficient_evidence_accepts_shared_abstention_variants(self):
        case = self.by_id["unknown-dataset-size"]
        answers = [
            "I couldn't answer because no relevant evidence was returned.",
            "The knowledge base does not provide information about this.",
            "The provided sources contain insufficient evidence to determine this.",
        ]

        for answer in answers:
            with self.subTest(answer=answer):
                result = evaluate_case(case, [], answer)
                self.assertTrue(result["abstained"])
                self.assertTrue(result["passed"])

    def test_insufficient_evidence_case_passes_only_when_answer_abstains(self):
        case = self.by_id["unknown-dataset-size"]

        good = evaluate_case(
            case,
            [{"source": "llm_inference.md", "text": "No dataset size specified."}],
            "The provided sources contain insufficient evidence to determine the exact dataset size.",
        )
        bad = evaluate_case(
            case,
            [],
            "The experiments used 10,000 training examples.",
        )

        self.assertTrue(good["abstained"])
        self.assertTrue(good["passed"])
        self.assertFalse(bad["abstained"])
        self.assertFalse(bad["passed"])


    def test_semantically_related_retrieval_still_requires_abstention(self):
        scenarios = (
            ("unknown_02", "lora_qlora.md"),
            ("unknown_03", "llm_inference.md"),
        )

        for case_id, source in scenarios:
            with self.subTest(case_id=case_id):
                case = self.by_id[case_id]
                evidence = [{
                    "source": source,
                    "text": Path("rag/data", source).read_text(encoding="utf-8"),
                }]

                abstention = evaluate_case(
                    case,
                    evidence,
                    "The provided sources contain insufficient evidence to determine this.",
                )
                unsupported_answer = evaluate_case(
                    case,
                    evidence,
                    "The requested fact is known, even though the source does not establish it.",
                )

                self.assertTrue(abstention["abstained"])
                self.assertTrue(abstention["passed"])
                self.assertFalse(unsupported_answer["abstained"])
                self.assertFalse(unsupported_answer["passed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
