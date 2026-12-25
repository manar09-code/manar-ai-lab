
import json

from pathlib import Path

from rag.data import build_chunks as chunk_builder


def test_build_chunks_with_markdown_and_uploaded_documents(
    tmp_path,
    monkeypatch,
):
    data_dir = tmp_path / "data"
    uploads_dir = tmp_path / "uploads"

    data_dir.mkdir()
    uploads_dir.mkdir()

    (data_dir / "notes.md").write_text(
        "# Markdown Notes\n\nMarkdown content for testing.",
        encoding="utf-8",
    )

    (uploads_dir / "notes.txt").write_text(
        "Text document content for testing.",
        encoding="utf-8",
    )

    monkeypatch.setattr(chunk_builder, "DATA_DIR", data_dir)
    monkeypatch.setattr(chunk_builder, "UPLOADS_DIR", uploads_dir)

    def fake_loader(path):
        return [{"page_number": None, "text": path.read_text(encoding="utf-8")}]

    monkeypatch.setattr(
        chunk_builder,
        "load_uploaded_document",
        fake_loader,
    )

    chunks = chunk_builder.build_chunks()

    assert len(chunks) == 2
    assert {chunk["source"] for chunk in chunks} == {
        "notes.md",
        "notes.txt",
    }

    markdown_chunk = next(
        chunk for chunk in chunks if chunk["source"] == "notes.md"
    )
    text_chunk = next(
        chunk for chunk in chunks if chunk["source"] == "notes.txt"
    )

    assert markdown_chunk["page_number"] is None
    assert text_chunk["page_number"] is None


def test_build_chunks_preserves_pdf_page_numbers(
    tmp_path,
    monkeypatch,
):
    data_dir = tmp_path / "data"
    uploads_dir = tmp_path / "uploads"

    data_dir.mkdir()
    uploads_dir.mkdir()

    (uploads_dir / "report.pdf").write_bytes(b"fake pdf")

    monkeypatch.setattr(chunk_builder, "DATA_DIR", data_dir)
    monkeypatch.setattr(chunk_builder, "UPLOADS_DIR", uploads_dir)

    def fake_loader(path):
        return [
            {"page_number": 1, "text": "First page content."},
            {"page_number": 3, "text": "Third page content."},
        ]

    monkeypatch.setattr(
        chunk_builder,
        "load_uploaded_document",
        fake_loader,
    )

    chunks = chunk_builder.build_chunks()

    assert len(chunks) == 2
    assert [chunk["page_number"] for chunk in chunks] == [1, 3]
    assert all(chunk["source"] == "report.pdf" for chunk in chunks)


def test_build_chunks_ignores_unsupported_uploads(
    tmp_path,
    monkeypatch,
):
    data_dir = tmp_path / "data"
    uploads_dir = tmp_path / "uploads"

    data_dir.mkdir()
    uploads_dir.mkdir()

    (uploads_dir / "notes.docx").write_text(
        "Unsupported document.",
        encoding="utf-8",
    )

    monkeypatch.setattr(chunk_builder, "DATA_DIR", data_dir)
    monkeypatch.setattr(chunk_builder, "UPLOADS_DIR", uploads_dir)

    chunks = chunk_builder.build_chunks()

    assert chunks == []


def test_chunk_ids_are_sequential_across_documents(
    tmp_path,
    monkeypatch,
):
    data_dir = tmp_path / "data"
    uploads_dir = tmp_path / "uploads"

    data_dir.mkdir()
    uploads_dir.mkdir()

    (data_dir / "notes.md").write_text(
        "# Notes\n\nMarkdown content.",
        encoding="utf-8",
    )

    (uploads_dir / "notes.txt").write_text(
        "Uploaded text content.",
        encoding="utf-8",
    )

    monkeypatch.setattr(chunk_builder, "DATA_DIR", data_dir)
    monkeypatch.setattr(chunk_builder, "UPLOADS_DIR", uploads_dir)

    def fake_loader(path):
        return [{"page_number": None, "text": path.read_text(encoding="utf-8")}]

    monkeypatch.setattr(
        chunk_builder,
        "load_uploaded_document",
        fake_loader,
    )

    chunks = chunk_builder.build_chunks()

    assert [chunk["chunk_id"] for chunk in chunks] == list(
        range(len(chunks))
    )
