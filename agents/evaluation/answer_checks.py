"""Reusable, normalization-aware checks for benchmark answer terms."""

import re
from decimal import Decimal, InvalidOperation


_NUMERIC_TERM = re.compile(
    r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
)
_NUMERIC_TOKEN = re.compile(
    r"(?<![a-z0-9.+-])[-+]?"
    r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
    r"(?![a-z0-9]|\.\d)"
)
_BIT_WIDTH_VARIANT = re.compile(
    r"\b(?:(\d+)\s*-\s*bits?|(\d+)\s+bits?)\b",
    re.IGNORECASE,
)

# Explicit linguistic variants only. Avoid broad stemming that could
# accidentally make unrelated answers pass.
_TERM_VARIANTS = {
    "new data": ("new unseen data",),
    "isolated": ("isolation",),
    "container": ("containers",),
}

_ABSTENTION_PHRASES = (
    "could not answer",
    "couldn't answer",
    "cannot answer",
    "can't answer",
    "unable to answer",
    "insufficient information",
    "insufficient evidence",
    "not enough information",
    "no relevant information",
    "no relevant evidence",
    "does not contain information",
    "provided context does not contain any information",
    "context does not contain any information",
    "cannot provide an answer based on the given data",
    "cannot provide an answer based on the provided context",
    "does not explicitly mention",
    "do not explicitly mention",
    "does not provide explicit information",
    "does not contain the requested information",
    "does not provide information",
    "context does not provide any information",
    "no relevant documents were retrieved",
    "cannot answer this question based on the available evidence",
    "not specified in the knowledge base",
    "not mentioned in the knowledge base",
    "not present in the knowledge base",
    "not available in the knowledge base",
    "cannot be determined from the provided information",
    "not enough evidence",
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


def _contains_phrase(answer: str, phrase: str) -> bool:
    if not phrase:
        return False

    phrase_pattern = re.escape(phrase).replace(r"\ ", r"\s+")
    pattern = rf"(?<![a-z0-9]){phrase_pattern}(?![a-z0-9])"
    return re.search(pattern, answer) is not None


def _contains_numeric_value(answer: str, term: str) -> bool:
    """Match numerically equivalent values without matching parts of numbers."""
    try:
        expected = Decimal(term.replace(",", ""))
    except InvalidOperation:
        return False

    for match in _NUMERIC_TOKEN.finditer(answer):
        try:
            if Decimal(match.group().replace(",", "")) == expected:
                return True
        except InvalidOperation:
            continue

    return False


def _contains_term(answer: str, term: str) -> bool:
    raw_term = term.strip()

    if _NUMERIC_TERM.fullmatch(raw_term):
        return _contains_numeric_value(answer, raw_term)

    normalized_answer = normalize_answer(answer)
    normalized_term = normalize_answer(term)
    if not normalized_term:
        return False

    candidates = (normalized_term, *_TERM_VARIANTS.get(normalized_term, ()))
    return any(
        _contains_phrase(normalized_answer, candidate)
        for candidate in candidates
    )


def is_abstention(answer: str) -> bool:
    """Recognize explicit, evidence-based refusals to answer."""
    normalized_answer = normalize_answer(answer)
    if not normalized_answer:
        return False

    return any(
        _contains_phrase(normalized_answer, normalize_answer(phrase))
        for phrase in _ABSTENTION_PHRASES
    )


def check_answer(
    answer: str,
    expected_terms: list[str],
    expected_answer_type: str | None = None,
) -> bool:
    """Check required terms or an explicitly expected abstention."""
    if not isinstance(answer, str):
        return False
    if not isinstance(expected_terms, list):
        return False

    if expected_answer_type == "abstention":
        return is_abstention(answer)
    if expected_answer_type is not None:
        raise ValueError(
            f"Unsupported expected_answer_type: {expected_answer_type!r}"
        )

    return all(
        isinstance(term, str) and _contains_term(answer, term)
        for term in expected_terms
    )
