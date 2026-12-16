import unittest

from agents.evaluation.citation_checks import (
    check_citations,
    get_retrieved_sources,
)


class TestCitationChecks(unittest.TestCase):
    def setUp(self):
        self.history = [
            {
                "tool": "rag_search",
                "result": {
                    "found": True,
                    "results": [
                        {"source": "lora_qlora.md"},
                        {"source": "llm_inference.md"},
                        {"source": "lora_qlora.md"},
                    ],
                },
            }
        ]

    def test_extracts_unique_retrieved_sources(self):
        self.assertEqual(
            get_retrieved_sources(self.history),
            ["lora_qlora.md", "llm_inference.md"],
        )

    def test_accepts_exact_retrieved_source_citation(self):
        self.assertTrue(check_citations(
            "The setup uses NF4. [Source: lora_qlora.md]",
            self.history,
        ))

    def test_accepts_case_insensitive_source_label(self):
        self.assertTrue(check_citations(
            "The setup uses NF4. [source: lora_qlora.md]",
            self.history,
        ))

    def test_accepts_any_one_of_multiple_retrieved_sources(self):
        self.assertTrue(check_citations(
            "Metrics are listed here. [Source: llm_inference.md]",
            self.history,
        ))

    def test_rejects_missing_citation(self):
        self.assertFalse(check_citations(
            "The setup uses NF4.",
            self.history,
        ))

    def test_rejects_unretrieved_source(self):
        self.assertFalse(check_citations(
            "The setup uses NF4. [Source: unrelated.md]",
            self.history,
        ))

    def test_rejects_failed_rag_search(self):
        history = [{
            "tool": "rag_search",
            "result": {"found": False, "results": []},
        }]
        self.assertFalse(check_citations(
            "Answer. [Source: lora_qlora.md]",
            history,
        ))

    def test_ignores_non_rag_tool_results(self):
        history = [{
            "tool": "calculator",
            "result": {"source": "lora_qlora.md"},
        }]
        self.assertEqual(get_retrieved_sources(history), [])

    def test_rejects_non_string_answer(self):
        self.assertFalse(check_citations(None, self.history))

    def test_rejects_empty_history(self):
        self.assertFalse(check_citations("Answer.", []))


if __name__ == "__main__":
    unittest.main(verbosity=2)
