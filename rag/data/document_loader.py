
from pathlib import Path

from pypdf import PdfReader


SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


class DocumentLoadError(Exception):
    """Raised when a document cannot be loaded or contains no usable text."""


def load_document(path: Path) -> list[dict]:
    """
    Extract text from a PDF or TXT document.

    Returns a list of page records:
    {
        "page_number": int | None,
        "text": str
    }

    TXT documents are represented as one logical page with page_number=None.
    """

    path = Path(path)

    if not path.exists() or not path.is_file():
        raise DocumentLoadError("Document does not exist or is not a file.")

    extension = path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise DocumentLoadError(
            f"Unsupported file format: {extension or 'no extension'}"
        )

    try:
        if extension == ".pdf":
            reader = PdfReader(str(path))

            if reader.is_encrypted:
                raise DocumentLoadError("Encrypted PDF files are not supported.")

            pages = []

            for page_number, page in enumerate(reader.pages, start=1):
                text = (page.extract_text() or "").strip()

                if text:
                    pages.append(
                        {
                            "page_number": page_number,
                            "text": text,
                        }
                    )

        else:
            text = path.read_text(encoding="utf-8-sig").strip()

            pages = (
                [{"page_number": None, "text": text}]
                if text
                else []
            )

    except DocumentLoadError:
        raise
    except Exception as exc:
        raise DocumentLoadError(
            f"Failed to read document: {exc}"
        ) from exc

    if not pages:
        raise DocumentLoadError(
            "Document contains no extractable text."
        )

    return pages
