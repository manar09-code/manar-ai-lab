import threading
from typing import Any

from agents.core.rag_evidence import validate_evidence_records


_retriever = None
_retriever_lock = threading.Lock()
_retrieval_lock = threading.Lock()
MAX_TOP_K = 5


def search_knowledge_base(query: str, top_k: int = 3) -> dict[str, Any]:
    """Search the internal knowledge base with validated inputs and structured evidence."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")

    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise TypeError("top_k must be an integer")

    if not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"top_k must be between 1 and {MAX_TOP_K}")

    from rag.retrieval.retriever import Retriever

    global _retriever
    if _retriever is None:
        with _retriever_lock:
            if _retriever is None:
                _retriever = Retriever()

    with _retrieval_lock:
        results = _retriever.retrieve(query.strip(), top_k=top_k)

    if not isinstance(results, list):
        raise ValueError("Retriever must return a list of evidence records.")

    if not results:
        return {
            "found": False,
            "message": "No relevant information was found in the internal knowledge base.",
            "results": [],
        }

    evidence = validate_evidence_records(results)

    return {
        "found": True,
        "message": f"Found {len(evidence)} relevant knowledge-base result(s).",
        "results": evidence,
    }
