import unittest

from agents.core.tool_policy import (
    question_requires_calculator,
    question_requires_rag,
)


class TestCalculatorPolicy(unittest.TestCase):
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

    def test_general_question_does_not_require_calculator(self):
        self.assertFalse(
            question_requires_calculator("What is QLoRA and why is it useful?")
        )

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

    def test_general_question_does_not_require_rag(self):
        self.assertFalse(
            question_requires_rag("What is QLoRA and why is it useful?")
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestRequiredToolSequence(unittest.TestCase):
    def test_knowledge_base_then_calculator(self):
        from agents.core.tool_policy import required_tool_sequence

        question = (
            "According to the internal knowledge base, how many bits are used? "
            "Then square that number."
        )
        self.assertEqual(
            required_tool_sequence(question),
            ["rag_search", "calculator"],
        )

    def test_calculation_only(self):
        from agents.core.tool_policy import required_tool_sequence

        self.assertEqual(required_tool_sequence("What is 4^2?"), ["calculator"])

    def test_knowledge_base_only(self):
        from agents.core.tool_policy import required_tool_sequence

        self.assertEqual(
            required_tool_sequence("According to the knowledge base, what is QLoRA?"),
            ["rag_search"],
        )

    def test_general_question_requires_no_forced_tool(self):
        from agents.core.tool_policy import required_tool_sequence

        self.assertEqual(
            required_tool_sequence("What is QLoRA and why is it useful?"),
            [],
        )
