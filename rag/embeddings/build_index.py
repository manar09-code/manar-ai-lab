
import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


CHUNKS_FILE = Path("rag/data/chunks.json")
INDEX_FILE = Path("rag/embeddings/faiss.index")
METADATA_FILE = Path("rag/embeddings/metadata.json")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

SUPPORTED_DOCUMENT_TYPES = {"markdown", "pdf", "txt"}


def load_chunks() -> list[dict]:
    with CHUNKS_FILE.open("r", encoding="utf-8") as f:
        return json.load(f)


def validate_chunks(chunks: list[dict]) -> None:
    """Validate chunk content and metadata before indexing."""

    if not isinstance(chunks, list) or not chunks:
        raise ValueError("Cannot build an index from an empty chunk list.")

    required_fields = {
        "chunk_id",
        "document_id",
        "document_type",
        "source",
        "title",
        "chunk_index",
        "text",
        "word_count",
        "page_number",
    }

    seen_chunk_ids = set()

    for position, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            raise ValueError(f"Chunk at position {position} must be a dictionary.")

        missing_fields = required_fields - chunk.keys()

        if missing_fields:
            raise ValueError(
                f"Chunk at position {position} is missing fields: "
                f"{sorted(missing_fields)}"
            )

        chunk_id = chunk["chunk_id"]

        if (
            not isinstance(chunk_id, int)
            or isinstance(chunk_id, bool)
            or chunk_id < 0
        ):
            raise ValueError(f"Invalid chunk_id at position {position}.")

        if chunk_id in seen_chunk_ids:
            raise ValueError(f"Duplicate chunk_id: {chunk_id}")

        seen_chunk_ids.add(chunk_id)

        document_id = chunk["document_id"]

        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError(f"Invalid document_id in chunk {chunk_id}.")

        document_type = chunk["document_type"]

        if document_type not in SUPPORTED_DOCUMENT_TYPES:
            raise ValueError(
                f"Unsupported document_type in chunk {chunk_id}: "
                f"{document_type}"
            )

        for field in ("source", "title", "text"):
            if not isinstance(chunk[field], str) or not chunk[field].strip():
                raise ValueError(
                    f"Invalid {field} in chunk {chunk_id}."
                )

        chunk_index = chunk["chunk_index"]

        if (
            not isinstance(chunk_index, int)
            or isinstance(chunk_index, bool)
            or chunk_index < 0
        ):
            raise ValueError(f"Invalid chunk_index in chunk {chunk_id}.")

        word_count = chunk["word_count"]

        if (
            not isinstance(word_count, int)
            or isinstance(word_count, bool)
            or word_count < 0
        ):
            raise ValueError(f"Invalid word_count in chunk {chunk_id}.")

        page_number = chunk["page_number"]

        if page_number is not None and (
            not isinstance(page_number, int)
            or isinstance(page_number, bool)
            or page_number < 1
        ):
            raise ValueError(f"Invalid page_number in chunk {chunk_id}.")


def build_index(chunks: list[dict]) -> None:
    validate_chunks(chunks)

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

    embeddings = np.asarray(embeddings, dtype="float32")

    if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
        raise ValueError(
            "Embedding count or dimensions do not match the chunk metadata."
        )

    if embeddings.shape[1] == 0:
        raise ValueError("Embedding dimension cannot be zero.")

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    if index.ntotal != len(chunks):
        raise ValueError(
            "FAISS index count does not match the metadata count."
        )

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
