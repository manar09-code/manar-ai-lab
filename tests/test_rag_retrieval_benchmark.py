import unittest

from rag.evaluation.run_retrieval_eval import (
    evaluate_retrieval_case,
    run_benchmark,
)


class FakeRetriever:
    def __init__(self, results_by_question):
        self.results_by_question = results_by_question
        self.calls = []

    def retrieve(self, question, top_k=3, similarity_threshold=0.30):
        self.calls.append((question, top_k, similarity_threshold))
        return self.results_by_question.get(question, [])


class TestRetrievalBenchmark(unittest.TestCase):
    def test_evaluate_case_finds_expected_source_rank(self):
        result = evaluate_retrieval_case(
            {"expected_sources": ["target.md"]},
            [
                {"rank": 1, "source": "other.md"},
                {"rank": 2, "source": "target.md"},
            ],
        )

        self.assertEqual(
            result,
            {"source_hit": True, "first_expected_rank": 2},
        )

    def test_benchmark_reports_source_hit_rate_and_mrr(self):
        cases = [
            {
                "id": "hit-first",
                "question": "question one",
                "expected_sources": ["one.md"],
                "insufficient_evidence": False,
            },
            {
                "id": "hit-second",
                "question": "question two",
                "expected_sources": ["two.md"],
                "insufficient_evidence": False,
            },
            {
                "id": "miss",
                "question": "question three",
                "expected_sources": ["missing.md"],
                "insufficient_evidence": False,
            },
            {
                "id": "unknown",
                "question": "question four",
                "expected_sources": [],
                "insufficient_evidence": True,
            },
        ]
        retriever = FakeRetriever(
            {
                "question one": [{"rank": 1, "source": "one.md", "score": 0.9}],
                "question two": [
                    {"rank": 1, "source": "other.md", "score": 0.8},
                    {"rank": 2, "source": "two.md", "score": 0.7},
                ],
                "question three": [{"rank": 1, "source": "other.md", "score": 0.6}],
                "question four": [{"rank": 1, "source": "generic.md", "score": 0.5}],
            }
        )

        report = run_benchmark(cases, retriever, top_k=2)

        self.assertEqual(report["answerable_cases"], 3)
        self.assertEqual(report["source_hits"], 2)
        self.assertAlmostEqual(report["source_hit_rate"], 2 / 3)
        self.assertAlmostEqual(report["mean_reciprocal_rank"], (1 + 0.5 + 0) / 3)
        self.assertEqual(len(report["cases"]), 4)
        self.assertNotIn("source_hit", report["cases"][3])
        self.assertIn("retrieved", report["cases"][3])
        self.assertTrue(report["cases"][3]["retrieval_returned_results"])
        self.assertEqual(report["insufficient_evidence_cases"], 1)
        self.assertEqual(report["insufficient_evidence_cases_with_retrieval"], 1)
        self.assertEqual(report["insufficient_evidence_retrieval_rate"], 1.0)
        self.assertEqual(len(retriever.calls), 4)
        self.assertTrue(all(call[2] == 0.30 for call in retriever.calls))
        self.assertTrue(all(call[1] == 2 for call in retriever.calls))
        self.assertEqual(report["similarity_threshold"], 0.30)
        self.assertEqual(report["keyword_fallback_min_cosine_score"], 0.18)

    def test_benchmark_reports_insufficient_evidence_retrieval_rate(self):
        cases = [
            {
                "id": "unknown-with-result",
                "question": "unknown question one",
                "expected_sources": [],
                "insufficient_evidence": True,
            },
            {
                "id": "unknown-without-result",
                "question": "unknown question two",
                "expected_sources": [],
                "insufficient_evidence": True,
            },
        ]
        retriever = FakeRetriever({
            "unknown question one": [
                {"rank": 1, "source": "generic.md", "score": 0.4}
            ],
            "unknown question two": [],
        })

        report = run_benchmark(cases, retriever)

        self.assertEqual(report["answerable_cases"], 0)
        self.assertEqual(report["insufficient_evidence_cases"], 2)
        self.assertEqual(
            report["insufficient_evidence_cases_with_retrieval"], 1
        )
        self.assertEqual(report["insufficient_evidence_retrieval_rate"], 0.5)
        self.assertTrue(report["cases"][0]["retrieval_returned_results"])
        self.assertFalse(report["cases"][1]["retrieval_returned_results"])

    def test_custom_similarity_threshold_is_reported(self):
        report = run_benchmark(
            [],
            FakeRetriever({}),
            similarity_threshold=0.25,
        )

        self.assertEqual(report["similarity_threshold"], 0.25)
        self.assertEqual(report["keyword_fallback_min_cosine_score"], 0.18)

    def test_invalid_similarity_threshold_is_rejected(self):
        for value in (-1.1, 1.1, True, "0.25"):
            with self.subTest(similarity_threshold=value):
                with self.assertRaises(ValueError):
                    run_benchmark(
                        [],
                        FakeRetriever({}),
                        similarity_threshold=value,
                    )

    def test_invalid_top_k_is_rejected(self):
        for value in (0, 6, True, 1.5):
            with self.subTest(top_k=value):
                with self.assertRaises(ValueError):
                    run_benchmark([], FakeRetriever({}), top_k=value)

    def test_duplicate_source_uses_earliest_rank(self):
        case = {"expected_sources": ["lora_qlora.md"]}
        retrieved = [
            {"rank": 1, "source": "lora_qlora.md"},
            {"rank": 2, "source": "llm_inference.md"},
            {"rank": 3, "source": "lora_qlora.md"},
        ]

        result = evaluate_retrieval_case(case, retrieved)

        self.assertTrue(result["source_hit"])
        self.assertEqual(result["first_expected_rank"], 1)

if __name__ == "__main__":
    unittest.main(verbosity=2)
