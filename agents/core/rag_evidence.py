import math
from typing import Any


SUPPORTED_DOCUMENT_TYPES = {"markdown", "pdf", "txt"}


def validate_evidence_records(records: Any) -> list[dict[str, Any]]:
    """Validate and normalize retrieved evidence records."""
    if not isinstance(records, list):
        raise ValueError("Retriever must return a list of evidence records.")

    evidence = []
    seen_chunk_ids = set()

    for position, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise ValueError(
                f"Evidence record {position} must be an object."
            )

        rank = record.get("rank")
        if isinstance(rank, bool) or not isinstance(rank, int) or rank != position:
            raise ValueError(
                f"Evidence record {position} must have sequential rank {position}."
            )

        score = record.get("score")
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError(
                f"Evidence record {position} must have a numeric similarity score."
            )

        try:
            score = float(score)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Evidence record {position} has an invalid similarity score."
            ) from exc

        if not math.isfinite(score):
            raise ValueError(
                f"Evidence record {position} must have a finite similarity score."
            )

        source = record.get("source")
        if not isinstance(source, str) or not source.strip():
            raise ValueError(
                f"Evidence record {position} must have a non-empty source filename."
            )

        chunk_id = record.get("chunk_id")
        if (
            isinstance(chunk_id, bool)
            or not isinstance(chunk_id, int)
            or chunk_id < 0
        ):
            raise ValueError(
                f"Evidence record {position} must have a non-negative integer chunk ID."
            )

        if chunk_id in seen_chunk_ids:
            raise ValueError(
                f"Evidence record {position} has a duplicate chunk ID."
            )
        seen_chunk_ids.add(chunk_id)

        text = record.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                f"Evidence record {position} must contain non-empty source text."
            )

        normalized = {
            "rank": rank,
            "score": score,
            "source": source.strip(),
            "chunk_id": chunk_id,
            "text": text,
        }

        document_id = record.get("document_id")
        if document_id is not None:
            if not isinstance(document_id, str) or not document_id.strip():
                raise ValueError(
                    f"Evidence record {position} has an invalid document ID."
                )
            normalized["document_id"] = document_id

        document_type = record.get("document_type")
        if document_type is not None:
            if (
                not isinstance(document_type, str)
                or document_type not in SUPPORTED_DOCUMENT_TYPES
            ):
                raise ValueError(
                    f"Evidence record {position} has an unsupported document type."
                )
            normalized["document_type"] = document_type

        chunk_index = record.get("chunk_index")
        if chunk_index is not None:
            if (
                isinstance(chunk_index, bool)
                or not isinstance(chunk_index, int)
                or chunk_index < 0
            ):
                raise ValueError(
                    f"Evidence record {position} has an invalid chunk index."
                )
            normalized["chunk_index"] = chunk_index

        page_number = record.get("page_number")
        if page_number is not None:
            if (
                isinstance(page_number, bool)
                or not isinstance(page_number, int)
                or page_number < 1
            ):
                raise ValueError(
                    f"Evidence record {position} has an invalid page number."
                )

        if document_type == "pdf" and page_number is None:
            raise ValueError(
                f"Evidence record {position} must have a page number for PDF evidence."
            )

        if document_type in {"markdown", "txt"} and page_number is not None:
            raise ValueError(
                f"Evidence record {position} cannot have a page number for {document_type} evidence."
            )

        if "page_number" in record:
            normalized["page_number"] = page_number

        evidence.append(normalized)

    return evidence
