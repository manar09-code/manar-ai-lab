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


    def test_invalid_top_k_rejected(self):
        invalid_values = (
            True,
            False,
            1.5,
            "3",
            0,
            -1,
            None,
        )

        for top_k in invalid_values:
            with self.subTest(top_k=top_k):
                with self.assertRaises((TypeError, ValueError)):
                    self.retriever.retrieve(
                        "QLoRA",
                        top_k=top_k,
                    )

    def test_invalid_similarity_threshold_rejected(self):
        invalid_values = (
            True,
            False,
            "0.3",
            None,
            float("nan"),
            float("inf"),
            float("-inf"),
            -1.1,
            1.1,
        )

        for threshold in invalid_values:
            with self.subTest(threshold=threshold):
                with self.assertRaises((TypeError, ValueError)):
                    self.retriever.retrieve(
                        "QLoRA",
                        similarity_threshold=threshold,
                    )

    def test_valid_similarity_threshold_boundaries_accepted(self):
        for threshold in (-1.0, 1.0):
            with self.subTest(threshold=threshold):
                with patch.object(
                    self.retriever,
                    "_retrieve_once",
                    return_value=[],
                ):
                    results = self.retriever.retrieve(
                        "QLoRA",
                        similarity_threshold=threshold,
                    )

                self.assertEqual(results, [])

    def test_result_ranking_is_sequential(self):
        results = self.retriever.retrieve(
            "How is LLM inference performance measured?",
            top_k=3,
        )

        ranks = [result["rank"] for result in results]

        self.assertEqual(ranks, list(range(1, len(ranks) + 1)))


    def test_optimizer_question_rejects_passage_without_optimizer_evidence(self):
        passage = {
            "source": "llm_inference.md",
            "chunk_id": 0,
            "score": 0.45,
            "rank": 1,
            "text": (
                "Qwen3-8B inference runs on an NVIDIA GPU using BF16 precision."
            ),
        }

        with patch.object(self.retriever, "_retrieve_once", return_value=[passage]):
            results = self.retriever.retrieve(
                "Which optimizer was used for original Qwen3 pretraining?"
            )

        self.assertEqual(results, [])

    def test_optimizer_question_accepts_named_optimizer_evidence(self):
        passage = {
            "source": "training.md",
            "chunk_id": 0,
            "score": 0.45,
            "rank": 1,
            "text": "The model was trained using the AdamW optimizer.",
        }

        with patch.object(self.retriever, "_retrieve_once", return_value=[passage]):
            results = self.retriever.retrieve(
                "Which optimizer was used for original Qwen3 pretraining?"
            )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["source"], "training.md")

    def test_gpu_training_count_question_rejects_generic_gpu_mention(self):
        passage = {
            "source": "llm_inference.md",
            "chunk_id": 0,
            "score": 0.45,
            "rank": 1,
            "text": (
                "Qwen3-8B inference runs on an NVIDIA GPU using BF16 precision."
            ),
        }

        with patch.object(self.retriever, "_retrieve_once", return_value=[passage]):
            results = self.retriever.retrieve(
                "How many GPUs trained the original Qwen3 model?"
            )

        self.assertEqual(results, [])

    def test_gpu_training_count_question_accepts_explicit_training_count(self):
        passage = {
            "source": "training.md",
            "chunk_id": 0,
            "score": 0.45,
            "rank": 1,
            "text": (
                "The original Qwen3 model was trained using 1024 GPUs."
            ),
        }

        with patch.object(self.retriever, "_retrieve_once", return_value=[passage]):
            results = self.retriever.retrieve(
                "How many GPUs trained the original Qwen3 model?"
            )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["source"], "training.md")


    def test_retrieve_once_skips_invalid_faiss_index(self):
        import numpy as np

        retriever = Retriever.__new__(Retriever)

        class FakeModel:
            def encode(self, *args, **kwargs):
                return np.array([[0.1, 0.2]], dtype="float32")

        class FakeIndex:
            ntotal = 2

            def search(self, query_embedding, k):
                return (
                    np.array([[0.9, 0.8]], dtype="float32"),
                    np.array([[0, -1]], dtype="int64"),
                )

        retriever.model = FakeModel()
        retriever.index = FakeIndex()
        retriever.metadata = [
            {
                "source": "valid.md",
                "chunk_id": 0,
                "text": "Valid evidence.",
            }
        ]

        results = retriever._retrieve_once(
            "test query",
            top_k=2,
            similarity_threshold=0.30,
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["source"], "valid.md")
        self.assertEqual(results[0]["rank"], 1)


    def test_retrieve_once_preserves_document_metadata(self):
        import numpy as np

        retriever = Retriever.__new__(Retriever)

        class FakeModel:
            def encode(self, *args, **kwargs):
                return np.array([[0.1, 0.2]], dtype="float32")

        class FakeIndex:
            ntotal = 1

            def search(self, query_embedding, k):
                return (
                    np.array([[0.9]], dtype="float32"),
                    np.array([[0]], dtype="int64"),
                )

        metadata = {
            "chunk_id": 0,
            "document_id": "sha256:test-document",
            "document_type": "pdf",
            "source": "report.pdf",
            "title": "Report",
            "chunk_index": 2,
            "page_number": 3,
            "text": "Evidence from page three.",
            "word_count": 5,
        }

        retriever.model = FakeModel()
        retriever.index = FakeIndex()
        retriever.metadata = [metadata]

        results = retriever._retrieve_once(
            "test query",
            top_k=1,
            similarity_threshold=0.30,
        )

        self.assertEqual(len(results), 1)

        for field, expected_value in metadata.items():
            self.assertEqual(results[0][field], expected_value)

        self.assertEqual(results[0]["rank"], 1)
        self.assertAlmostEqual(results[0]["score"], 0.9)


    def test_retrieve_once_overfetches_candidates(self):
        import numpy as np

        retriever = Retriever.__new__(Retriever)
        observed = {}

        class FakeModel:
            def encode(self, *args, **kwargs):
                return np.array([[0.1, 0.2]], dtype="float32")

        class FakeIndex:
            ntotal = 10

            def search(self, query_embedding, k):
                observed["k"] = k
                return (
                    np.array([[0.9, 0.8, 0.7, 0.6, 0.5, 0.4]], dtype="float32"),
                    np.array([[0, 1, 2, 3, 4, 5]], dtype="int64"),
                )

        retriever.model = FakeModel()
        retriever.index = FakeIndex()
        retriever.metadata = [
            {
                "source": f"doc_{i}.md",
                "chunk_id": i,
                "text": f"Evidence {i}.",
            }
            for i in range(6)
        ]

        results = retriever._retrieve_once(
            "test query",
            top_k=2,
            similarity_threshold=0.30,
        )

        self.assertEqual(observed["k"], 6)
        self.assertEqual(len(results), 2)

    def test_retrieve_once_prioritizes_document_coverage(self):
        import numpy as np

        retriever = Retriever.__new__(Retriever)

        class FakeModel:
            def encode(self, *args, **kwargs):
                return np.array([[0.1, 0.2]], dtype="float32")

        class FakeIndex:
            ntotal = 6

            def search(self, query_embedding, k):
                return (
                    np.array([[0.95, 0.90, 0.85, 0.80, 0.70, 0.60]], dtype="float32"),
                    np.array([[0, 1, 2, 3, 4, 5]], dtype="int64"),
                )

        retriever.model = FakeModel()
        retriever.index = FakeIndex()
        retriever.metadata = [
            {"document_id": "doc-A", "source": "a.md", "chunk_id": 0, "text": "A first."},
            {"document_id": "doc-A", "source": "a.md", "chunk_id": 1, "text": "A second."},
            {"document_id": "doc-B", "source": "b.md", "chunk_id": 0, "text": "B first."},
            {"document_id": "doc-A", "source": "a.md", "chunk_id": 2, "text": "A third."},
            {"document_id": "doc-C", "source": "c.md", "chunk_id": 0, "text": "C first."},
            {"document_id": "doc-D", "source": "d.md", "chunk_id": 0, "text": "D first."},
        ]

        results = retriever._retrieve_once(
            "test query",
            top_k=2,
            similarity_threshold=0.30,
        )

        self.assertEqual(len(results), 2)
        self.assertEqual(
            {result["document_id"] for result in results},
            {"doc-A", "doc-B"},
        )

    def test_retrieve_once_allows_multiple_chunks_from_same_document(self):
        import numpy as np

        retriever = Retriever.__new__(Retriever)

        class FakeModel:
            def encode(self, *args, **kwargs):
                return np.array([[0.1, 0.2]], dtype="float32")

        class FakeIndex:
            ntotal = 6

            def search(self, query_embedding, k):
                return (
                    np.array([[0.95, 0.90, 0.85, 0.80, 0.70, 0.60]], dtype="float32"),
                    np.array([[0, 1, 2, 3, 4, 5]], dtype="int64"),
                )

        retriever.model = FakeModel()
        retriever.index = FakeIndex()
        retriever.metadata = [
            {
                "document_id": "doc-A",
                "source": "a.md",
                "chunk_id": i,
                "text": f"Chunk {i}.",
            }
            for i in range(6)
        ]

        results = retriever._retrieve_once(
            "test query",
            top_k=3,
            similarity_threshold=0.30,
        )

        self.assertEqual(len(results), 3)
        self.assertEqual(
            [result["chunk_id"] for result in results],
            [0, 1, 2],
        )

if __name__ == "__main__":
    unittest.main(verbosity=2)