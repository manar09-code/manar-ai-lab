import unittest

from agents.core.tool_policy import (
    question_requires_calculator,
    question_requires_rag,
    required_tool_sequence,
)


class TestCalculatorPolicy(unittest.TestCase):
    def test_non_string_input_does_not_require_calculator(self):
        for question in (None, 123, [], {}):
            with self.subTest(question=question):
                self.assertFalse(question_requires_calculator(question))

    def test_square_after_retrieval(self):
        self.assertTrue(
            question_requires_calculator(
                "According to the knowledge base, how many bits are used? "
                "Then square that number."
            )
        )

    def test_multiply_retrieved_count(self):
        self.assertTrue(
            question_requires_calculator(
                "Count the modules and multiply the count by 3."
            )
        )

    def test_implicit_each_dataset_calculation(self):
        self.assertTrue(
            question_requires_calculator(
                "If each metric is measured on 7 datasets, how many results?"
            )
        )

    def test_numeric_expression(self):
        self.assertTrue(question_requires_calculator("What is 4^2?"))
        self.assertTrue(question_requires_calculator("Calculate 4**2."))


    def test_software_addition_requests_do_not_require_calculator(self):
        questions = [
            "Add a login button to the settings page.",
            "Add a new API endpoint.",
            "We added two new modules to the project.",
        ]

        for question in questions:
            with self.subTest(question=question):
                self.assertFalse(question_requires_calculator(question))

    def test_explicit_addition_requests_require_calculator(self):
        questions = [
            "Add 5 and 8.",
            "Add 5 to 8.",
        ]

        for question in questions:
            with self.subTest(question=question):
                self.assertTrue(question_requires_calculator(question))

    def test_math_terms_without_calculation_do_not_require_calculator(self):
        questions = [
            "What does the product manager do?",
            "What is the average case complexity of this algorithm?",
            "Explain percentage-based quantization.",
            "Explain matrix multiplication.",
            "What is the difference between addition and multiplication?",
            "Explain division in neural networks.",
            "What is a square matrix?",
        ]

        for question in questions:
            with self.subTest(question=question):
                self.assertFalse(question_requires_calculator(question))

    def test_math_terms_in_actual_calculations_require_calculator(self):
        questions = [
            "What is the product of 4 and 5?",
            "Calculate the average of 4 and 8.",
            "What is 4 times 5?",
            "What is the square of 4?",
        ]

        for question in questions:
            with self.subTest(question=question):
                self.assertTrue(question_requires_calculator(question))

    def test_general_question_does_not_require_calculator(self):
        self.assertFalse(
            question_requires_calculator("What is QLoRA and why is it useful?")
        )

    def test_non_string_input_does_not_require_rag(self):
        for question in (None, 123, [], {}):
            with self.subTest(question=question):
                self.assertFalse(question_requires_rag(question))

    def test_internal_knowledge_base_requires_rag(self):
        self.assertTrue(
            question_requires_rag(
                "According to the internal knowledge base, how many bits are used?"
            )
        )

    def test_knowledge_base_reference_requires_rag(self):
        self.assertTrue(
            question_requires_rag("The knowledge base lists four target modules.")
        )

    def test_documentation_reference_requires_rag(self):
        self.assertTrue(
            question_requires_rag(
                "According to our documentation, which deployment settings are required?"
            )
        )

    def test_readme_reference_requires_rag(self):
        self.assertTrue(
            question_requires_rag("What does the README say about API authentication?")
        )

    def test_provided_document_reference_requires_rag(self):
        self.assertTrue(
            question_requires_rag(
                "Based on the provided document, list the supported metrics."
            )
        )

    def test_retrieved_context_reference_requires_rag(self):
        self.assertTrue(
            question_requires_rag(
                "Using the retrieved context, identify the LoRA target modules."
            )
        )

    def test_general_question_does_not_require_rag(self):
        self.assertFalse(
            question_requires_rag("What is QLoRA and why is it useful?")
        )

    def test_mentioning_documentation_without_grounding_request_is_not_enough(self):
        self.assertFalse(
            question_requires_rag(
                "How should I write better documentation for a Python project?"
            )
        )


class TestRequiredToolSequence(unittest.TestCase):
    def test_knowledge_base_then_calculator(self):
        question = (
            "According to the internal knowledge base, how many bits are used? "
            "Then square that number."
        )
        self.assertEqual(
            required_tool_sequence(question),
            ["rag_search", "calculator"],
        )

    def test_document_grounded_calculation_uses_both_tools_in_order(self):
        question = (
            "Based on the project documentation, count the listed modules "
            "and multiply the count by 3."
        )
        self.assertEqual(
            required_tool_sequence(question),
            ["rag_search", "calculator"],
        )

    def test_calculation_only(self):
        self.assertEqual(required_tool_sequence("What is 4^2?"), ["calculator"])

    def test_knowledge_base_only(self):
        self.assertEqual(
            required_tool_sequence("According to the knowledge base, what is QLoRA?"),
            ["rag_search"],
        )

    def test_general_question_requires_no_forced_tool(self):
        self.assertEqual(
            required_tool_sequence("What is QLoRA and why is it useful?"),
            [],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
