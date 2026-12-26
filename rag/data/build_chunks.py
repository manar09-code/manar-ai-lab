
import hashlib
import json
import re
from pathlib import Path

from rag.data.document_loader import (
    load_document as load_uploaded_document,
)


DATA_DIR = Path("rag/data")
UPLOADS_DIR = Path("rag/uploads")
OUTPUT_FILE = DATA_DIR / "chunks.json"

CHUNK_SIZE_WORDS = 120
OVERLAP_WORDS = 25


def get_document_id(path: Path) -> str:
    """Generate a stable SHA-256 ID from the original file bytes."""
    file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    return f"sha256:{file_hash}"


def normalize_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_document(path: Path) -> tuple[str, str]:
    """Load an existing Markdown document."""
    text = path.read_text(encoding="utf-8")

    title_match = re.search(r"^#\s+(.+)$", text, re.MULTILINE)

    if title_match:
        title = title_match.group(1).strip()
        text = text[:title_match.start()] + text[title_match.end():]
    else:
        title = path.stem.replace("_", " ").title()

    return title, text


def split_into_paragraphs(text: str) -> list[str]:
    paragraphs = re.split(r"\n\s*\n", text)

    return [
        normalize_text(paragraph)
        for paragraph in paragraphs
        if normalize_text(paragraph)
    ]


def build_document_chunks(
    paragraphs: list[str],
    title: str,
) -> list[str]:
    chunks = []
    current_words = []

    for paragraph in paragraphs:
        paragraph_words = paragraph.split()

        if (
            current_words
            and len(current_words) + len(paragraph_words)
            > CHUNK_SIZE_WORDS
        ):
            chunks.append(" ".join(current_words))

            overlap = current_words[-OVERLAP_WORDS:]
            current_words = overlap + paragraph_words
        else:
            current_words.extend(paragraph_words)

    if current_words:
        chunks.append(" ".join(current_words))

    return [
        f"{title}\n\n{chunk}"
        for chunk in chunks
    ]


def build_chunks() -> list[dict]:
    markdown_documents = sorted(DATA_DIR.glob("*.md"))

    uploaded_documents = sorted(
        path
        for path in UPLOADS_DIR.glob("*")
        if path.is_file()
        and path.suffix.lower() in {".pdf", ".txt"}
    ) if UPLOADS_DIR.exists() else []

    all_chunks = []
    chunk_id = 0

    # Process existing Markdown documents.
    for document_path in markdown_documents:
        document_id = get_document_id(document_path)
        title, text = load_document(document_path)
        paragraphs = split_into_paragraphs(text)

        document_chunks = build_document_chunks(
            paragraphs,
            title,
        )

        for chunk_index, chunk_text in enumerate(document_chunks):
            all_chunks.append(
                {
                    "chunk_id": chunk_id,
                    "document_id": document_id,
                    "document_type": "markdown",
                    "source": document_path.name,
                    "title": title,
                    "chunk_index": chunk_index,
                    "text": chunk_text,
                    "word_count": len(chunk_text.split()),
                    "page_number": None,
                }
            )

            chunk_id += 1

    # Process uploaded PDF and TXT documents.
    for document_path in uploaded_documents:
        document_id = get_document_id(document_path)
        document_type = document_path.suffix.lower().lstrip(".")
        title = document_path.stem.replace("_", " ").title()

        pages = load_uploaded_document(document_path)
        chunk_index = 0

        for page in pages:
            paragraphs = split_into_paragraphs(page["text"])

            document_chunks = build_document_chunks(
                paragraphs,
                title,
            )

            for chunk_text in document_chunks:
                all_chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "document_id": document_id,
                        "document_type": document_type,
                        "source": document_path.name,
                        "title": title,
                        "chunk_index": chunk_index,
                        "text": chunk_text,
                        "word_count": len(chunk_text.split()),
                        "page_number": page["page_number"],
                    }
                )

                chunk_id += 1
                chunk_index += 1

    return all_chunks


def main() -> None:
    chunks = build_chunks()

    OUTPUT_FILE.write_text(
        json.dumps(
            chunks,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    markdown_count = len(list(DATA_DIR.glob("*.md")))

    uploaded_count = (
        len([
            path
            for path in UPLOADS_DIR.glob("*")
            if path.is_file()
            and path.suffix.lower() in {".pdf", ".txt"}
        ])
        if UPLOADS_DIR.exists()
        else 0
    )

    print(f"Markdown documents: {markdown_count}")
    print(f"Uploaded documents: {uploaded_count}")
    print(f"Total documents: {markdown_count + uploaded_count}")
    print(f"Chunks: {len(chunks)}")
    print(f"Saved to: {OUTPUT_FILE}")

    for chunk in chunks:
        page = chunk["page_number"]
        page_info = f" | Page {page}" if page is not None else ""

        print(
            f"[{chunk['chunk_id']:02d}] "
            f"{chunk['source']}{page_info} | "
            f"Chunk {chunk['chunk_index']} | "
            f"{chunk['word_count']} words"
        )


if __name__ == "__main__":
    main()
