import unittest

from agents.evaluation.answer_checks import check_answer, normalize_answer


class TestAnswerChecks(unittest.TestCase):
    def test_bit_width_accepts_hyphen_and_plural_variants(self):
        self.assertTrue(check_answer(
            "The setup uses 4 bits. The result is 16.",
            ["4-bit", "16"],
        ))

    def test_bit_width_accepts_canonical_form(self):
        self.assertTrue(check_answer(
            "The model uses 4-bit NF4 quantization.",
            ["4 bits", "NF4"],
        ))

    def test_numeric_term_does_not_match_inside_larger_number(self):
        self.assertFalse(check_answer("The answer is 14.", ["4"]))

    def test_numeric_term_matches_standalone_number(self):
        self.assertTrue(check_answer("The answer is 4.", ["4"]))

    def test_all_expected_terms_are_required(self):
        self.assertFalse(check_answer("The answer is 16.", ["4-bit", "16"]))

    def test_phrase_matching_ignores_case_and_punctuation(self):
        self.assertTrue(check_answer(
            "Measure TOKENS per second, with do_sample=False.",
            ["tokens per second", "do_sample=false"],
        ))

    def test_missing_term_fails(self):
        self.assertFalse(check_answer("The result is 12.", ["12", "15"]))

    def test_non_string_answer_fails(self):
        self.assertFalse(check_answer(None, ["12"]))

    def test_empty_expected_list_passes_for_string_answer(self):
        self.assertTrue(check_answer("Any answer", []))

    def test_normalize_answer(self):
        self.assertEqual(normalize_answer("Uses 4 bits; Result: 16!"),
                         "uses 4 bit result 16")


if __name__ == "__main__":
    unittest.main(verbosity=2)
