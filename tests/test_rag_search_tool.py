import sys
import threading
import time
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from agents.tools import rag_search


class FakeRetriever:
    def __init__(self):
        self.calls = []

    def retrieve(self, query, top_k=3):
        self.calls.append((query, top_k))
        return [
            {
                "rank": 1,
                "score": 0.82,
                "source": "guide.md",
                "chunk_id": 7,
                "text": "QLoRA uses quantization and low-rank adapters.",
            }
        ]


class TestRagSearchTool(unittest.TestCase):
    def setUp(self):
        self.retriever = FakeRetriever()
        rag_search._retriever = self.retriever

    def tearDown(self):
        rag_search._retriever = None

    def test_returns_structured_evidence_and_trims_query(self):
        result = rag_search.search_knowledge_base("  What is QLoRA?  ", top_k=2)

        self.assertTrue(result["found"])
        self.assertEqual(self.retriever.calls, [("What is QLoRA?", 2)])
        self.assertEqual(result["results"], [{
            "rank": 1,
            "score": 0.82,
            "source": "guide.md",
            "chunk_id": 7,
            "text": "QLoRA uses quantization and low-rank adapters.",
        }])

    def test_empty_or_non_string_query_is_rejected_before_retrieval(self):
        for query in ("", "   ", None, 42):
            with self.subTest(query=query):
                with self.assertRaises(ValueError):
                    rag_search.search_knowledge_base(query)
        self.assertEqual(self.retriever.calls, [])

    def test_top_k_must_be_integer_and_within_bounds(self):
        for top_k in (True, 1.5, "2", 0, -1, 6):
            with self.subTest(top_k=top_k):
                expected = TypeError if isinstance(top_k, (bool, float, str)) else ValueError
                with self.assertRaises(expected):
                    rag_search.search_knowledge_base("query", top_k=top_k)
        self.assertEqual(self.retriever.calls, [])

    def test_rejects_malformed_retriever_evidence(self):
        valid = {
            "rank": 1,
            "score": 0.82,
            "source": "guide.md",
            "chunk_id": 7,
            "text": "QLoRA uses quantization.",
        }

        invalid_records = [
            None,
            {key: value for key, value in valid.items() if key != "source"},
            {**valid, "rank": True},
            {**valid, "rank": 0},
            {**valid, "score": float("nan")},
            {**valid, "score": float("inf")},
            {**valid, "score": "0.82"},
            {**valid, "source": " "},
            {**valid, "chunk_id": -1},
            {**valid, "text": "  "},
        ]

        class StaticRetriever:
            def __init__(self, results):
                self.results = results

            def retrieve(self, query, top_k=3):
                return self.results

        for record in invalid_records:
            with self.subTest(record=record):
                rag_search._retriever = StaticRetriever([record])
                with self.assertRaises(ValueError):
                    rag_search.search_knowledge_base("QLoRA")

    def test_concurrent_initialization_creates_one_retriever(self):
        previous_retriever = rag_search._retriever
        rag_search._retriever = None

        barrier = threading.Barrier(8)
        initialization_count = 0
        count_lock = threading.Lock()

        class SlowRetriever:
            def __init__(self):
                nonlocal initialization_count
                with count_lock:
                    initialization_count += 1
                time.sleep(0.05)

            def retrieve(self, query, top_k=3):
                return []

        try:
            with patch(
                "rag.retrieval.retriever.Retriever",
                SlowRetriever,
            ):
                def search(_):
                    barrier.wait(timeout=3)
                    return rag_search.search_knowledge_base("test query")

                with ThreadPoolExecutor(max_workers=8) as executor:
                    results = list(executor.map(search, range(8)))

            self.assertEqual(initialization_count, 1)
            self.assertTrue(all(result["found"] is False for result in results))
        finally:
            rag_search._retriever = previous_retriever

    def test_concurrent_retrieval_calls_are_serialized(self):
        previous_retriever = rag_search._retriever
        barrier = threading.Barrier(8)
        state_lock = threading.Lock()

        class ConcurrentRetriever:
            def __init__(self):
                self.active = 0
                self.max_active = 0

            def retrieve(self, query, top_k=3):
                with state_lock:
                    self.active += 1
                    self.max_active = max(self.max_active, self.active)
                try:
                    time.sleep(0.05)
                    return []
                finally:
                    with state_lock:
                        self.active -= 1

        retriever = ConcurrentRetriever()
        try:
            rag_search._retriever = retriever

            def search(_):
                barrier.wait(timeout=3)
                return rag_search.search_knowledge_base("concurrent query")

            with ThreadPoolExecutor(max_workers=8) as executor:
                results = list(executor.map(search, range(8)))

            self.assertTrue(all(result["found"] is False for result in results))
            self.assertEqual(retriever.max_active, 1)
        finally:
            rag_search._retriever = previous_retriever

    def test_rejects_non_list_retriever_results(self):
        class InvalidRetriever:
            def retrieve(self, query, top_k=3):
                return {"unexpected": "dictionary"}

        rag_search._retriever = InvalidRetriever()

        with self.assertRaisesRegex(
            ValueError,
            "Retriever must return a list of evidence records",
        ):
            rag_search.search_knowledge_base("test query")

    def test_no_results_returns_explicit_not_found_payload(self):
        class EmptyRetriever:
            def retrieve(self, query, top_k=3):
                return []

        rag_search._retriever = EmptyRetriever()
        result = rag_search.search_knowledge_base("not in corpus")

        self.assertFalse(result["found"])
        self.assertEqual(result["results"], [])
        self.assertIn("No relevant information", result["message"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
