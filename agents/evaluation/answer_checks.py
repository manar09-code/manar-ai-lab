"""Reusable, normalization-aware checks for benchmark answer terms."""

import re


_NUMERIC_TERM = re.compile(r"\d+(?:\.\d+)?")
_BIT_WIDTH_VARIANT = re.compile(
    r"\b(?:(\d+)\s*-\s*bits?|(\d+)\s+bits?)\b",
    re.IGNORECASE,
)


def normalize_answer(text: str) -> str:
    """Normalize case and punctuation, including '4 bits' vs. '4-bit'."""
    if not isinstance(text, str):
        return ""

    def normalize_bit_width(match: re.Match) -> str:
        number = match.group(1) or match.group(2)
        return f"{number}-bit"

    text = _BIT_WIDTH_VARIANT.sub(normalize_bit_width, text.casefold())
    text = re.sub(r"[^a-z0-9@.]+", " ", text)
    return " ".join(text.split())


def _contains_term(answer: str, term: str) -> bool:
    normalized_term = normalize_answer(term)
    if not normalized_term:
        return False

    # Numeric checks must not match digits embedded in other numbers:
    # e.g. the expected number 4 must not match 14.
    if _NUMERIC_TERM.fullmatch(normalized_term):
        pattern = (
            rf"(?<![a-z0-9.]){re.escape(normalized_term)}"
            rf"(?![a-z0-9]|\.\d)"
        )
        return re.search(pattern, answer) is not None

    phrase_pattern = re.escape(normalized_term).replace(r"\ ", r"\s+")
    pattern = rf"(?<![a-z0-9]){phrase_pattern}(?![a-z0-9])"
    return re.search(pattern, answer) is not None


def check_answer(answer: str, expected_terms: list[str]) -> bool:
    """Return True only when every expected term occurs after normalization."""
    if not isinstance(answer, str):
        return False
    if not isinstance(expected_terms, list):
        return False

    normalized_answer = normalize_answer(answer)
    return all(
        isinstance(term, str) and _contains_term(normalized_answer, term)
        for term in expected_terms
    )
