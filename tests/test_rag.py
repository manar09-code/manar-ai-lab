import unittest
from unittest.mock import patch

from rag.retrieval.retriever import Retriever, expand_rag_query


class TestRAGRetrieval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.retriever = Retriever()

    def test_relevant_query_returns_results(self):
        results = self.retriever.retrieve(
            "How does QLoRA reduce GPU memory usage?"
        )

        self.assertGreater(len(results), 0)
        self.assertGreaterEqual(results[0]["score"], 0.30)

    def test_unrelated_query_returns_no_results(self):
        results = self.retriever.retrieve(
            "What is the capital of Tunisia?"
        )

        self.assertEqual(results, [])

    def test_keyword_fallback_recovers_device_mapping_query(self):
        results = self.retriever.retrieve(
            "Transformers automatic device mapping"
        )

        self.assertTrue(results)
        self.assertEqual(results[0]["source"], "llm_inference.md")
        self.assertEqual(results[0]["retrieval_method"], "keyword_fallback")
        self.assertGreaterEqual(results[0]["lexical_match_count"], 3)
        self.assertGreaterEqual(results[0]["lexical_coverage"], 0.50)
        self.assertLess(results[0]["score"], 0.30)

    def test_keyword_fallback_recovers_nf4_quantization_query(self):
        results = self.retriever.retrieve(
            "The internal knowledge base describes 4-bit NF4 quantization. "
            "Multiply the bit width by 11."
        )

        self.assertTrue(results)
        self.assertEqual(results[0]["source"], "lora_qlora.md")
        self.assertEqual(results[0]["retrieval_method"], "keyword_fallback")
        self.assertGreaterEqual(results[0]["lexical_match_count"], 3)
        self.assertGreaterEqual(results[0]["lexical_coverage"], 0.50)

    def test_keyword_fallback_threshold_policy(self):
        scenarios = [
            ({}, [0.30, 0.18]),
            ({"similarity_threshold": 0.30}, [0.30, 0.18]),
            ({"similarity_threshold": 0.25}, [0.25, 0.25]),
            ({"similarity_threshold": 0.90}, [0.90, 0.90]),
        ]

        for kwargs, expected_thresholds in scenarios:
            observed_thresholds = []

            def fake_retrieve_once(query, top_k, similarity_threshold):
                observed_thresholds.append(similarity_threshold)
                return []

            with self.subTest(kwargs=kwargs):
                with patch.object(
                    self.retriever,
                    "_retrieve_once",
                    side_effect=fake_retrieve_once,
                ):
                    results = self.retriever.retrieve(
                        "Transformers automatic device mapping",
                        **kwargs,
                    )

                self.assertEqual(results, [])
                self.assertEqual(observed_thresholds, expected_thresholds)

    def test_keyword_fallback_respects_custom_threshold_on_low_score_match(self):
        query = (
            "According to the internal knowledge base, "
            "what does Transformers automatic device mapping do?"
        )

        for threshold in (0.25, 0.90):
            with self.subTest(threshold=threshold):
                results = self.retriever.retrieve(
                    query,
                    similarity_threshold=threshold,
                )
                self.assertEqual(results, [])

    def test_keyword_fallback_rejects_unsupported_dataset_size_query(self):
        results = self.retriever.retrieve(
            "What exact number of training examples was used in the experiments?"
        )

        self.assertEqual(results, [])

    def test_rag_pipeline_query_recovers_with_expansion(self):
        results = self.retriever.retrieve(
            "What are the main steps in a typical RAG pipeline?"
        )

        self.assertTrue(results)
        self.assertEqual(results[0]["source"], "rag_systems.md")
        self.assertGreaterEqual(results[0]["score"], 0.30)

    def test_successful_original_retrieval_does_not_expand(self):
        with patch.object(
            self.retriever,
            "_retrieve_once",
            return_value=[{"source": "original.md", "score": 0.8, "rank": 1}],
        ) as retrieve_once:
            results = self.retriever.retrieve(
                "What are the main steps in a typical RAG pipeline?"
            )

        self.assertEqual(results[0]["source"], "original.md")
        retrieve_once.assert_called_once_with(
            "What are the main steps in a typical RAG pipeline?",
            3,
            0.30,
        )

    def test_query_expansion_only_targets_rag_queries(self):
        expanded = expand_rag_query(
            "What are the main steps in a typical RAG pipeline?"
        )
        self.assertIsNotNone(expanded)
        self.assertIn("vector index", expanded)

        self.assertIsNone(
            expand_rag_query("What is the capital of Tunisia?")
        )

    def test_query_with_technical_terms_is_not_expanded(self):
        self.assertIsNone(
            expand_rag_query(
                "RAG uses documents, chunks, embeddings, a vector index, "
                "and a language model."
            )
        )

    def test_query_with_one_technical_term_still_expands(self):
        expanded = expand_rag_query(
            "What are the steps in a RAG embeddings pipeline?"
        )

        self.assertIsNotNone(expanded)
        self.assertIn("vector index", expanded)

    def test_rag_pipeline_query_retrieves_expected_source_at_lower_threshold(self):
        results = self.retriever.retrieve(
            "What are the main steps in a typical RAG pipeline?",
            top_k=3,
            similarity_threshold=0.25,
        )

        self.assertGreater(len(results), 0)
        self.assertEqual(results[0]["source"], "rag_systems.md")
        self.assertGreaterEqual(results[0]["score"], 0.25)

    def test_empty_query_rejected(self):
        with self.assertRaises(ValueError):
            self.retriever.retrieve("")

    def test_invalid_threshold_rejected(self):
        with self.assertRaises(ValueError):
            self.retriever.retrieve(
                "QLoRA",
                similarity_threshold=1.5,
            )

    def test_result_ranking_is_sequential(self):
        results = self.retriever.retrieve(
            "How is LLM inference performance measured?",
            top_k=3,
        )

        ranks = [result["rank"] for result in results]

        self.assertEqual(ranks, list(range(1, len(ranks) + 1)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
