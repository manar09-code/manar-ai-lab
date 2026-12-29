import re


EXPLICIT_CALCULATION = re.compile(
    r"\b(?:calculat\w*|multiply|multiplied|multiplying|"
    r"divide|divided|dividing|subtract\w*|sum)\b|"
    r"\badd(?:ed)?\s+[-+]?\d+(?:\.\d+)?\s+(?:and|to)\s+"
    r"[-+]?\d+(?:\.\d+)?\b|"
    r"\bsquare(?:d)?\s+(?:that|the)\s+(?:number|value)\b|"
    r"\bsquare\s+(?:it|this\s+(?:number|value))\b|"
    r"\bsquare(?:d)?\s+of\s+[-+]?\d+(?:\.\d+)?\b|"
    r"\b[-+]?\d+(?:\.\d+)?\s+squared\b|"
    r"\b(?:product|average|mean|percentage|percent|total)\s+of\s+"
    r"[-+]?\d+(?:\.\d+)?\b|"
    r"\b[-+]?\d+(?:\.\d+)?\s+(?:times|plus|minus)\s+"
    r"[-+]?\d+(?:\.\d+)?\b|"
    r"\b(?:addition|multiplication|division)\s+of\s+"
    r"[-+]?\d+(?:\.\d+)?\s+(?:and|by)\s+[-+]?\d+(?:\.\d+)?\b",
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

DOCUMENT_GROUNDED_REFERENCE = re.compile(
    r"\b(?:according\s+to|based\s+on|from|in|using|per|what\s+does)\s+"
    r"(?:(?:the|our|this|provided|internal|retrieved|project|supplied|attached)\s+)*"
    r"(?:docs?|documentation|readme|source\s+document|provided\s+document|"
    r"project\s+notes|design\s+notes|retrieved\s+context|supplied\s+file)\b",
    re.IGNORECASE,
)

PROJECT_SPECIFIC_REFERENCE = re.compile(
    r"\bmanar\s+ai\s+lab\b|"
    r"\b(?:in|for|inside|within)\s+(?:the\s+)?"
    r"(?:this\s+project|our\s+project|this\s+repository|"
    r"our\s+codebase|the\s+codebase|our\s+implementation)\b",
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
    """Require retrieval for explicit knowledge-base or document-grounded requests."""
    if not isinstance(question, str):
        return False

    return any(
        pattern.search(question)
        for pattern in (
            KNOWLEDGE_BASE_REFERENCE,
            DOCUMENT_GROUNDED_REFERENCE,
            PROJECT_SPECIFIC_REFERENCE,
        )
    )


def required_tool_sequence(question: str) -> list[str]:
    """Return the required tool order inferred from the user question."""
    sequence = []
    if question_requires_rag(question):
        sequence.append("rag_search")
    if question_requires_calculator(question):
        sequence.append("calculator")
    return sequence
