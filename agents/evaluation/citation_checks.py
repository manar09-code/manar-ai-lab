
"""Citation-compliance checks for retrieval-grounded benchmark answers."""

import re


_SOURCE_CITATION = re.compile(
    r"\[\s*Source\s*:\s*([^\]]+?)\s*\]",
    re.IGNORECASE,
)

_PAGE_SUFFIX = re.compile(
    r"^(.*?)\s*,\s*page\s+(\d+)\s*$",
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


def get_retrieved_source_pages(
    tool_history: list[dict] | None,
) -> dict[str, set[int]]:
    """Return page numbers retrieved for each source filename."""
    source_pages = {}

    for call in tool_history or []:
        if call.get("tool") != "rag_search":
            continue

        result = call.get("result") or {}
        if not result.get("found"):
            continue

        for item in result.get("results", []):
            source = item.get("source")
            page_number = item.get("page_number")

            if (
                isinstance(source, str)
                and source.strip()
                and isinstance(page_number, int)
                and not isinstance(page_number, bool)
                and page_number >= 1
            ):
                source = source.strip()
                source_pages.setdefault(source, set()).add(page_number)

    return source_pages


def check_citations(
    answer: str,
    tool_history: list[dict] | None,
) -> bool:
    """Return True when the answer cites at least one retrieved source."""
    if not isinstance(answer, str):
        return False

    retrieved_sources = set(get_retrieved_sources(tool_history))
    if not retrieved_sources:
        return False

    retrieved_pages = get_retrieved_source_pages(tool_history)

    for match in _SOURCE_CITATION.findall(answer):
        citation = match.strip()
        page_match = _PAGE_SUFFIX.fullmatch(citation)

        if page_match:
            source = page_match.group(1).strip()
            page_number = int(page_match.group(2))

            if page_number in retrieved_pages.get(source, set()):
                return True

        elif citation in retrieved_sources:
            # Backward compatibility with filename-only citations.
            return True

    return False
