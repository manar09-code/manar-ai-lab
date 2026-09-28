from rag.retrieval.retriever import Retriever


_retriever = None


def search_knowledge_base(query: str, top_k: int = 3) -> list[dict]:
    global _retriever

    if _retriever is None:
        _retriever = Retriever()

    results = _retriever.retrieve(query, top_k=top_k)

    return [
        {
            "rank": result["rank"],
            "score": result["score"],
            "source": result["source"],
            "chunk_id": result["chunk_id"],
            "text": result["text"],
        }
        for result in results
    ]
