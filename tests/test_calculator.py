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


if __name__ == "__main__":
    unittest.main(verbosity=2)
