import json
import re
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer


INDEX_FILE = Path("rag/embeddings/faiss.index")
METADATA_FILE = Path("rag/embeddings/metadata.json")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_SIMILARITY_THRESHOLD = 0.30
RAG_QUERY_EXPANSION = (
    "Retrieval augmented generation pipeline: documents, chunks, "
    "embeddings, vector index, language model"
)


def expand_rag_query(query: str) -> str | None:
    """Return a domain-specific fallback for RAG queries, otherwise None."""
    if not re.search(
        r"\bRAG\b|retrieval[- ]augmented generation",
        query,
        re.IGNORECASE,
    ):
        return None

    technical_term_patterns = (
        r"\bdocuments?\b",
        r"\bchunks?\b",
        r"\bembeddings?\b",
        r"\bvector index\b",
        r"\blanguage model\b",
    )

    already_has_domain_terms = all(
        re.search(pattern, query, re.IGNORECASE)
        for pattern in technical_term_patterns
    )

    if not already_has_domain_terms:
        return f"{query.strip()} {RAG_QUERY_EXPANSION}"

    return None


class Retriever:
    def __init__(
        self,
        index_file: Path = INDEX_FILE,
        metadata_file: Path = METADATA_FILE,
        model_name: str = MODEL_NAME,
    ):
        self.model = SentenceTransformer(model_name)

        self.index = faiss.read_index(str(index_file))

        with metadata_file.open("r", encoding="utf-8") as f:
            self.metadata = json.load(f)

    def _retrieve_once(
        self,
        query: str,
        top_k: int,
        similarity_threshold: float,
    ) -> list[dict]:
        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")

        scores, indices = self.index.search(
            query_embedding,
            min(top_k, self.index.ntotal),
        )

        results = []

        for score, index_id in zip(scores[0], indices[0]):
            if index_id < 0:
                continue

            score = float(score)

            if score < similarity_threshold:
                continue

            chunk = self.metadata[index_id].copy()
            chunk["score"] = score
            results.append(chunk)

        results.sort(key=lambda item: item["score"], reverse=True)

        for rank, chunk in enumerate(results, start=1):
            chunk["rank"] = rank

        return results

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    ) -> list[dict]:
        if not query or not query.strip():
            raise ValueError("query must not be empty")

        if similarity_threshold < -1.0 or similarity_threshold > 1.0:
            raise ValueError("similarity_threshold must be between -1.0 and 1.0")

        results = self._retrieve_once(query.strip(), top_k, similarity_threshold)
        if results:
            return results

        # Use expansion only as a fallback: do not change successful retrievals
        # or relax the configured similarity threshold.
        expanded_query = expand_rag_query(query)
        if expanded_query is None:
            return []

        return self._retrieve_once(expanded_query, top_k, similarity_threshold)


def main() -> None:
    retriever = Retriever()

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

        results = retriever.retrieve(query, top_k=2)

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
