"""Citation-compliance checks for retrieval-grounded benchmark answers."""

import re


_SOURCE_CITATION = re.compile(
    r"\[\s*Source\s*:\s*([^\]]+?)\s*\]",
    re.IGNORECASE,
)


def get_retrieved_sources(tool_history: list[dict] | None) -> list[str]:
    """Return unique source filenames returned by RAG search calls."""
    sources = []

    for call in tool_history or []:
        if call.get("tool") != "rag_search":
            continue

        result = call.get("result") or {}
        if not result.get("found"):
            continue

        for item in result.get("results", []):
            source = item.get("source")
            if isinstance(source, str) and source.strip():
                source = source.strip()
                if source not in sources:
                    sources.append(source)

    return sources


def check_citations(
    answer: str,
    tool_history: list[dict] | None,
) -> bool:
    """Return True when the answer cites at least one retrieved source."""
    if not isinstance(answer, str):
        return False

    retrieved_sources = get_retrieved_sources(tool_history)
    if not retrieved_sources:
        return False

    cited_sources = {
        match.strip()
        for match in _SOURCE_CITATION.findall(answer)
    }

    return bool(cited_sources.intersection(retrieved_sources))
