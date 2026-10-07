import unittest

from rag.retrieval.retriever import Retriever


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

        self.assertEqual(
            ranks,
            list(range(1, len(ranks) + 1)),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
