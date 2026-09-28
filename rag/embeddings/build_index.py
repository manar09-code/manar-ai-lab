import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


CHUNKS_FILE = Path("rag/data/chunks.json")
INDEX_FILE = Path("rag/embeddings/faiss.index")
METADATA_FILE = Path("rag/embeddings/metadata.json")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_chunks() -> list[dict]:
    with CHUNKS_FILE.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_index(chunks: list[dict]) -> None:
    print(f"Loading embedding model: {MODEL_NAME}")

    model = SentenceTransformer(MODEL_NAME)

    texts = [chunk["text"] for chunk in chunks]

    print(f"Embedding {len(texts)} chunks...")

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    embeddings = embeddings.astype("float32")

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    faiss.write_index(index, str(INDEX_FILE))

    METADATA_FILE.write_text(
        json.dumps(
            chunks,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print("Index built successfully.")
    print(f"Embedding model: {MODEL_NAME}")
    print(f"Chunks indexed: {index.ntotal}")
    print(f"Embedding dimension: {dimension}")
    print(f"Index: {INDEX_FILE}")
    print(f"Metadata: {METADATA_FILE}")


def main() -> None:
    chunks = load_chunks()
    build_index(chunks)


if __name__ == "__main__":
    main()
