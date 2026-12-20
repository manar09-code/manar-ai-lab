import unittest

from agents.evaluation.answer_checks import (
    check_answer,
    is_abstention,
    normalize_answer,
)
from agents.evaluation.answer_checks import (
    _contains_numeric_value,
    _contains_phrase,
)


class TestAnswerChecks(unittest.TestCase):
    def test_normalize_answer_rejects_non_string(self):
        self.assertEqual(normalize_answer(None), "")
        self.assertEqual(normalize_answer(123), "")

    def test_phrase_match_rejects_empty_phrase(self):
        self.assertFalse(_contains_phrase("some answer", ""))

    def test_numeric_match_rejects_invalid_expected_value(self):
        self.assertFalse(_contains_numeric_value("The result is 12.", "not-a-number"))

    def test_empty_expected_term_does_not_match(self):
        self.assertFalse(check_answer("Some answer", ["   "]))

    def test_empty_answer_is_not_an_abstention(self):
        self.assertFalse(is_abstention(""))
        self.assertFalse(is_abstention("   "))

    def test_non_list_expected_terms_are_rejected(self):
        self.assertFalse(check_answer("Some answer", "answer"))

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

    def test_integer_term_matches_equivalent_decimal(self):
        self.assertTrue(check_answer("The result is 20.0.", ["20"]))
        self.assertTrue(check_answer("The result is 304.0.", ["304"]))

    def test_positive_number_does_not_match_negative_value(self):
        self.assertFalse(check_answer("The result is -3.", ["3"]))

    def test_negative_number_matches_negative_value(self):
        self.assertTrue(check_answer("The result is -3.", ["-3"]))

    def test_negative_expected_value_does_not_match_positive_value(self):
        self.assertFalse(check_answer("The result is 3.", ["-3"]))

    def test_thousands_separator_matches_unformatted_value(self):
        self.assertTrue(check_answer("The result is 1,000.", ["1000"]))
        self.assertTrue(check_answer("The result is 1000.", ["1,000"]))

    def test_number_does_not_match_part_of_thousands_value(self):
        self.assertFalse(check_answer("The result is 1,000.", ["1"]))

    def test_integer_term_does_not_match_fractional_value(self):
        self.assertFalse(check_answer("The result is 20.5.", ["20"]))
        self.assertFalse(check_answer("The result is 4.5.", ["4"]))

    def test_numeric_term_does_not_match_numeric_prefix(self):
        self.assertFalse(check_answer("The result is 14.0.", ["4"]))
        self.assertFalse(check_answer("The result is 304.", ["30"]))

    def test_isolated_accepts_isolation(self):
        self.assertTrue(check_answer(
            "Each unit is tested in isolation.",
            ["isolated"],
        ))

    def test_container_accepts_plural(self):
        self.assertTrue(check_answer(
            "Docker packages applications into containers.",
            ["container"],
        ))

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

    def test_abstention_accepts_no_relevant_evidence(self):
        answer = (
            "I couldn't answer this from the internal knowledge base "
            "because no relevant evidence was returned."
        )
        self.assertTrue(is_abstention(answer))
        self.assertTrue(check_answer(answer, [], "abstention"))

    def test_abstention_accepts_equivalent_information_wording(self):
        self.assertTrue(is_abstention(
            "The knowledge base does not provide information about this."
        ))
        self.assertTrue(is_abstention(
            "The knowledge base does not contain information about this."
        ))

    def test_abstention_accepts_does_not_explicitly_mention(self):
        self.assertTrue(is_abstention(
            "The knowledge base does not explicitly mention the optimizer."
        ))

    def test_abstention_accepts_does_not_provide_explicit_information(self):
        self.assertTrue(is_abstention(
            "The knowledge base does not provide explicit information "
            "about the number of GPUs."
        ))

    def test_new_data_accepts_new_unseen_data(self):
        self.assertTrue(check_answer(
            "The model performs poorly on new, unseen data.",
            ["new data"],
        ))

    def test_abstention_does_not_accept_a_normal_answer(self):
        self.assertFalse(is_abstention(
            "The capital of Tunisia is Tunis."
        ))
        self.assertFalse(check_answer(
            "The capital of Tunisia is Tunis.", [], "abstention"
        ))

    def test_unknown_answer_type_is_rejected(self):
        with self.assertRaises(ValueError):
            check_answer("I don't know.", [], "maybe")

    def test_normalize_answer(self):
        self.assertEqual(
            normalize_answer("Uses 4 bits; Result: 16!"),
            "uses 4 bit result 16",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)


def test_abstention_accepts_do_not_explicitly_mention():
    answer = (
        "The search results do not explicitly mention "
        "the number of GPUs used."
    )
    assert is_abstention(answer)


def test_abstention_accepts_requested_information_missing():
    answer = (
        "The internal knowledge base does not contain "
        "the requested information."
    )
    assert is_abstention(answer)
