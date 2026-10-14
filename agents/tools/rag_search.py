

_retriever = None


def search_knowledge_base(query: str, top_k: int = 3) -> list[dict]:
    from rag.retrieval.retriever import Retriever
    global _retriever

    if _retriever is None:
        _retriever = Retriever()

    results = _retriever.retrieve(query, top_k=top_k)

    if not results:
        return {
            "found": False,
            "message": "No relevant information was found in the internal knowledge base.",
            "results": [],
        }

    return {
        "found": True,
        "message": f"Found {len(results)} relevant knowledge-base result(s).",
        "results": [
            {
                "rank": result["rank"],
                "score": result["score"],
                "source": result["source"],
                "chunk_id": result["chunk_id"],
                "text": result["text"],
            }
            for result in results
        ],
    }
