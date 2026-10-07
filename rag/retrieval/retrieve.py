from rag.retrieval.retriever import Retriever


_retriever = None


def retrieve(
    query: str,
    top_k: int = 3,
    similarity_threshold: float = 0.30,
) -> list[dict]:
    global _retriever

    if _retriever is None:
        _retriever = Retriever()

    return _retriever.retrieve(
        query,
        top_k=top_k,
        similarity_threshold=similarity_threshold,
    )


def main() -> None:
    queries = [
        "How does QLoRA reduce GPU memory usage?",
        "How do you measure LLM inference performance?",
        "What is retrieval augmented generation?",
        "What is the capital of Tunisia?",
    ]

    for query in queries:
        print()
        print("=" * 80)
        print(f"QUERY: {query}")
        print("=" * 80)

        results = retrieve(query, top_k=2)

        if not results:
            print("No relevant results found.")
            continue

        for result in results:
            print()
            print(
                f"#{result['rank']} "
                f"score={result['score']:.4f} "
                f"source={result['source']} "
                f"chunk={result['chunk_id']}"
            )
            print(result["text"])


if __name__ == "__main__":
    main()
