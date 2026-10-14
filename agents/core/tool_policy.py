import re


EXPLICIT_CALCULATION = re.compile(
    r"\b(?:calculat\w*|comput\w*|multiply|multiplied|multiplying|"
    r"multiplication|divide|divided|dividing|division|square|squared|"
    r"subtract\w*|addition|add|added|sum|product|times|plus|minus|"
    r"total|average|mean|percentage|percent|arithmetic|exponent\w*)\b",
    re.IGNORECASE,
)

IMPLICIT_CALCULATION = re.compile(
    r"\b(?:each|per)\b.*\b\d+(?:\.\d+)?\b",
    re.IGNORECASE,
)

NUMERIC_EXPRESSION = re.compile(
    r"\d+(?:\.\d+)?\s*(?:\*\*|[+\-*/^])\s*\d+(?:\.\d+)?"
)

KNOWLEDGE_BASE_REFERENCE = re.compile(
    r"\b(?:internal\s+)?knowledge[\s-]+base\b|\binternal\s+kb\b",
    re.IGNORECASE,
)


def question_requires_calculator(question: str) -> bool:
    """Detect explicit arithmetic requests and common implicit calculations."""
    if not isinstance(question, str):
        return False

    return any(
        pattern.search(question)
        for pattern in (
            EXPLICIT_CALCULATION,
            IMPLICIT_CALCULATION,
            NUMERIC_EXPRESSION,
        )
    )


def question_requires_rag(question: str) -> bool:
    """Require retrieval when the question explicitly refers to the knowledge base."""
    return (
        isinstance(question, str)
        and KNOWLEDGE_BASE_REFERENCE.search(question) is not None
    )



def required_tool_sequence(question: str) -> list[str]:
    """Return the required tool order inferred from the user question."""
    sequence = []
    if question_requires_rag(question):
        sequence.append("rag_search")
    if question_requires_calculator(question):
        sequence.append("calculator")
    return sequence
