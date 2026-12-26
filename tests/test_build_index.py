
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np

from rag.embeddings import build_index as index_builder


def make_chunk(
    chunk_id=0,
    document_id="sha256:abc123",
    document_type="pdf",
    source="report.pdf",
    title="Report",
    chunk_index=0,
    text="Example document content.",
    word_count=3,
    page_number=1,
):
    return {
        "chunk_id": chunk_id,
        "document_id": document_id,
        "document_type": document_type,
        "source": source,
        "title": title,
        "chunk_index": chunk_index,
        "text": text,
        "word_count": word_count,
        "page_number": page_number,
    }


class TestBuildIndex(unittest.TestCase):

    def test_valid_metadata_is_preserved(self):
        chunks = [
            make_chunk(chunk_id=0),
            make_chunk(
                chunk_id=1,
                chunk_index=1,
                text="Second document chunk.",
            ),
        ]

        fake_model = MagicMock()
        fake_model.encode.return_value = np.array(
            [[0.1, 0.2], [0.3, 0.4]],
            dtype="float32",
        )

        fake_index = MagicMock()
        fake_index.ntotal = 2

        with tempfile.TemporaryDirectory() as temp_dir:
            metadata_path = Path(temp_dir) / "metadata.json"
            index_path = Path(temp_dir) / "faiss.index"

            with (
                patch.object(index_builder, "SentenceTransformer", return_value=fake_model),
                patch.object(index_builder.faiss, "IndexFlatIP", return_value=fake_index),
                patch.object(index_builder.faiss, "write_index"),
                patch.object(index_builder, "METADATA_FILE", metadata_path),
                patch.object(index_builder, "INDEX_FILE", index_path),
            ):
                index_builder.build_index(chunks)

            saved_metadata = json.loads(
                metadata_path.read_text(encoding="utf-8")
            )

        self.assertEqual(saved_metadata, chunks)
        self.assertEqual(saved_metadata[0]["document_id"], "sha256:abc123")
        self.assertEqual(saved_metadata[0]["page_number"], 1)
        self.assertEqual(saved_metadata[1]["chunk_index"], 1)

    def test_embeddings_and_metadata_have_matching_counts(self):
        chunks = [
            make_chunk(chunk_id=0),
            make_chunk(chunk_id=1, chunk_index=1),
        ]

        fake_model = MagicMock()
        fake_model.encode.return_value = np.array(
            [[0.1, 0.2]],
            dtype="float32",
        )

        with patch.object(
            index_builder,
            "SentenceTransformer",
            return_value=fake_model,
        ):
            with self.assertRaisesRegex(
                ValueError,
                "Embedding count or dimensions",
            ):
                index_builder.build_index(chunks)

    def test_empty_chunk_list_is_rejected(self):
        with patch.object(index_builder, "SentenceTransformer") as mock_model:
            with self.assertRaisesRegex(ValueError, "empty chunk list"):
                index_builder.build_index([])

            mock_model.assert_not_called()

    def test_missing_metadata_field_is_rejected(self):
        chunk = make_chunk()
        del chunk["document_id"]

        with self.assertRaisesRegex(ValueError, "missing fields"):
            index_builder.validate_chunks([chunk])

    def test_duplicate_chunk_ids_are_rejected(self):
        chunks = [
            make_chunk(chunk_id=0),
            make_chunk(chunk_id=0, chunk_index=1),
        ]

        with self.assertRaisesRegex(ValueError, "Duplicate chunk_id"):
            index_builder.validate_chunks(chunks)

    def test_unsupported_document_type_is_rejected(self):
        chunk = make_chunk(document_type="docx")

        with self.assertRaisesRegex(ValueError, "Unsupported document_type"):
            index_builder.validate_chunks([chunk])

    def test_invalid_page_number_is_rejected(self):
        chunk = make_chunk(page_number=0)

        with self.assertRaisesRegex(ValueError, "Invalid page_number"):
            index_builder.validate_chunks([chunk])

    def test_negative_chunk_index_is_rejected(self):
        chunk = make_chunk(chunk_index=-1)

        with self.assertRaisesRegex(ValueError, "Invalid chunk_index"):
            index_builder.validate_chunks([chunk])

    def test_invalid_document_id_is_rejected(self):
        chunk = make_chunk(document_id="")

        with self.assertRaisesRegex(ValueError, "Invalid document_id"):
            index_builder.validate_chunks([chunk])


if __name__ == "__main__":
    unittest.main()
