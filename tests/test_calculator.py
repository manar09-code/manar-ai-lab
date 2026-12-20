import unittest

from agents.tools.calculator import calculate


class TestCalculator(unittest.TestCase):
    def test_basic_arithmetic(self):
        self.assertEqual(calculate("12 * 5"), 60)

    def test_python_exponent_operator(self):
        self.assertEqual(calculate("4 ** 2"), 16)

    def test_caret_exponent_operator(self):
        self.assertEqual(calculate("4^2"), 16)

    def test_parentheses_and_division(self):
        self.assertEqual(calculate("(120 + 80) / 4"), 50)

    def test_rejects_unknown_names(self):
        with self.assertRaises((ValueError, NameError)):
            calculate("2 + unknown")

    def test_rejects_unsupported_calls(self):
        with self.assertRaises((ValueError, TypeError)):
            calculate("__import__('os').system('echo unsafe')")

    def test_rejects_boolean_values(self):
        with self.assertRaises(ValueError):
            calculate("True + 1")

    def test_rejects_expressions_that_are_too_long(self):
        with self.assertRaises(ValueError):
            calculate("1+" * 101 + "1")

    def test_rejects_excessive_exponents(self):
        with self.assertRaises(ValueError):
            calculate("2 ** 101")

    def test_rejects_results_above_magnitude_limit(self):
        with self.assertRaises(ValueError):
            calculate("1000000 ** 3")

    def test_rejects_non_finite_numbers(self):
        with self.assertRaises(ValueError):
            calculate("1e309")

    def test_rejects_excessive_expression_complexity(self):
        with self.assertRaises(ValueError):
            calculate("+".join(["1"] * 60))


    def test_rejects_non_string_input(self):
        with self.assertRaises(TypeError):
            calculate(123)

    def test_rejects_empty_expression(self):
        for expression in ("", "   ", "\\t"):
            with self.subTest(expression=expression):
                with self.assertRaises(ValueError):
                    calculate(expression)

    def test_rejects_invalid_syntax(self):
        for expression in ("2 +", "2 **", "((3 + 4)"):
            with self.subTest(expression=expression):
                with self.assertRaises(ValueError):
                    calculate(expression)

    def test_supports_unary_plus_and_minus(self):
        self.assertEqual(calculate("-5"), -5)
        self.assertEqual(calculate("+5"), 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
