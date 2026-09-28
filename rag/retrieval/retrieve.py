import json
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer


INDEX_FILE = Path("rag/embeddings/faiss.index")
METADATA_FILE = Path("rag/embeddings/metadata.json")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_metadata() -> list[dict]:
    with METADATA_FILE.open("r", encoding="utf-8") as f:
        return json.load(f)


def retrieve(
    query: str,
    top_k: int = 3,
) -> list[dict]:
    model = SentenceTransformer(MODEL_NAME)

    index = faiss.read_index(str(INDEX_FILE))
    metadata = load_metadata()

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")

    scores, indices = index.search(
        query_embedding,
        min(top_k, index.ntotal),
    )

    results = []

    for score, index_id in zip(scores[0], indices[0]):
        if index_id < 0:
            continue

        chunk = metadata[index_id].copy()
        chunk["score"] = float(score)

        results.append(chunk)

    return results


def main() -> None:
    queries = [
        "How does QLoRA reduce GPU memory usage?",
        "How do you measure LLM inference performance?",
        "What is retrieval augmented generation?",
    ]

    for query in queries:
        print()
        print("=" * 80)
        print(f"QUERY: {query}")
        print("=" * 80)

        results = retrieve(query, top_k=2)

        for rank, result in enumerate(results, start=1):
            print()
            print(
                f"#{rank} "
                f"score={result['score']:.4f} "
                f"source={result['source']} "
                f"chunk={result['chunk_id']}"
            )
            print(result["text"])


if __name__ == "__main__":
    main()
