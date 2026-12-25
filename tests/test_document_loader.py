
import pytest

from rag.data import document_loader
from rag.data.document_loader import DocumentLoadError, load_document


def test_load_txt_document(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("Hello from Manar AI Lab.", encoding="utf-8")

    result = load_document(file_path)

    assert result == [
        {
            "page_number": None,
            "text": "Hello from Manar AI Lab.",
        }
    ]


def test_load_txt_with_utf8_bom(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text(
        "\ufeffDocument with BOM.",
        encoding="utf-8",
    )

    result = load_document(file_path)

    assert result[0]["text"] == "Document with BOM."


def test_empty_txt_rejected(tmp_path):
    file_path = tmp_path / "empty.txt"
    file_path.write_text("", encoding="utf-8")

    with pytest.raises(DocumentLoadError, match="no extractable text"):
        load_document(file_path)


def test_missing_file_rejected(tmp_path):
    file_path = tmp_path / "missing.txt"

    with pytest.raises(DocumentLoadError, match="does not exist"):
        load_document(file_path)


def test_unsupported_extension_rejected(tmp_path):
    file_path = tmp_path / "sample.docx"
    file_path.write_text("Content", encoding="utf-8")

    with pytest.raises(DocumentLoadError, match="Unsupported file format"):
        load_document(file_path)


def test_pdf_pages_preserve_page_numbers(tmp_path, monkeypatch):
    file_path = tmp_path / "sample.pdf"
    file_path.touch()

    class FakePage:
        def __init__(self, text):
            self.text = text

        def extract_text(self):
            return self.text

    class FakeReader:
        def __init__(self, path):
            self.is_encrypted = False
            self.pages = [
                FakePage("First page content."),
                FakePage("   "),
                FakePage("Third page content."),
            ]

    monkeypatch.setattr(document_loader, "PdfReader", FakeReader)

    result = load_document(file_path)

    assert result == [
        {
            "page_number": 1,
            "text": "First page content.",
        },
        {
            "page_number": 3,
            "text": "Third page content.",
        },
    ]


def test_encrypted_pdf_rejected(tmp_path, monkeypatch):
    file_path = tmp_path / "encrypted.pdf"
    file_path.touch()

    class FakeReader:
        def __init__(self, path):
            self.is_encrypted = True

    monkeypatch.setattr(document_loader, "PdfReader", FakeReader)

    with pytest.raises(DocumentLoadError, match="Encrypted PDF"):
        load_document(file_path)


def test_pdf_without_extractable_text_rejected(tmp_path, monkeypatch):
    file_path = tmp_path / "scanned.pdf"
    file_path.touch()

    class FakePage:
        def extract_text(self):
            return ""

    class FakeReader:
        def __init__(self, path):
            self.is_encrypted = False
            self.pages = [FakePage()]

    monkeypatch.setattr(document_loader, "PdfReader", FakeReader)

    with pytest.raises(DocumentLoadError, match="no extractable text"):
        load_document(file_path)


def test_corrupted_pdf_error_is_wrapped(tmp_path, monkeypatch):
    file_path = tmp_path / "corrupted.pdf"
    file_path.touch()

    class FakeReader:
        def __init__(self, path):
            raise ValueError("Invalid PDF structure")

    monkeypatch.setattr(document_loader, "PdfReader", FakeReader)

    with pytest.raises(DocumentLoadError, match="Failed to read document"):
        load_document(file_path)
