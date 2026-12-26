
import unittest

from agents.evaluation.citation_checks import (
    check_citations,
    get_retrieved_sources,
    get_retrieved_source_pages,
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

    def test_accepts_valid_pdf_page_citation(self):
        history = [{
            "tool": "rag_search",
            "result": {
                "found": True,
                "results": [
                    {"source": "report.pdf", "page_number": 3},
                ],
            },
        }]

        self.assertTrue(check_citations(
            "The result is documented here. [Source: report.pdf, page 3]",
            history,
        ))

    def test_rejects_unretrieved_pdf_page(self):
        history = [{
            "tool": "rag_search",
            "result": {
                "found": True,
                "results": [
                    {"source": "report.pdf", "page_number": 3},
                ],
            },
        }]

        self.assertFalse(check_citations(
            "The result is documented here. [Source: report.pdf, page 5]",
            history,
        ))

    def test_rejects_page_from_wrong_document(self):
        history = [{
            "tool": "rag_search",
            "result": {
                "found": True,
                "results": [
                    {"source": "report.pdf", "page_number": 3},
                ],
            },
        }]

        self.assertFalse(check_citations(
            "The result is documented here. [Source: other.pdf, page 3]",
            history,
        ))

    def test_accepts_filename_only_citation_for_pdf(self):
        history = [{
            "tool": "rag_search",
            "result": {
                "found": True,
                "results": [
                    {"source": "report.pdf", "page_number": 3},
                ],
            },
        }]

        self.assertTrue(check_citations(
            "The result is documented here. [Source: report.pdf]",
            history,
        ))

    def test_extracts_retrieved_pages_by_source(self):
        history = [{
            "tool": "rag_search",
            "result": {
                "found": True,
                "results": [
                    {"source": "report.pdf", "page_number": 3},
                    {"source": "report.pdf", "page_number": 5},
                    {"source": "other.pdf", "page_number": 2},
                    {"source": "notes.txt", "page_number": None},
                ],
            },
        }]

        self.assertEqual(
            get_retrieved_source_pages(history),
            {
                "report.pdf": {3, 5},
                "other.pdf": {2},
            },
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
