import json
import re
from pathlib import Path


DATA_DIR = Path("rag/data")
OUTPUT_FILE = DATA_DIR / "chunks.json"

CHUNK_SIZE_WORDS = 120
OVERLAP_WORDS = 25


def normalize_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_document(path: Path) -> tuple[str, str]:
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
    documents = sorted(
        DATA_DIR.glob("*.md")
    )

    all_chunks = []
    chunk_id = 0

    for document_path in documents:
        title, text = load_document(document_path)
        paragraphs = split_into_paragraphs(text)

        document_chunks = build_document_chunks(
            paragraphs,
            title,
        )

        for chunk_text in document_chunks:
            all_chunks.append(
                {
                    "chunk_id": chunk_id,
                    "source": document_path.name,
                    "title": title,
                    "text": chunk_text,
                    "word_count": len(chunk_text.split()),
                }
            )

            chunk_id += 1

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

    print(f"Documents: {len(list(DATA_DIR.glob('*.md')))}")
    print(f"Chunks: {len(chunks)}")
    print(f"Saved to: {OUTPUT_FILE}")

    for chunk in chunks:
        print(
            f"[{chunk['chunk_id']:02d}] "
            f"{chunk['source']} | "
            f"{chunk['word_count']} words"
        )


if __name__ == "__main__":
    main()
