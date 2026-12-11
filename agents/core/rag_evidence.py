import math
from typing import Any


def validate_evidence_records(records: Any) -> list[dict[str, Any]]:
    """Validate and normalize retrieved evidence records."""
    if not isinstance(records, list):
        raise ValueError("Retriever must return a list of evidence records.")

    evidence = []

    for position, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise ValueError(
                f"Evidence record {position} must be an object."
            )

        rank = record.get("rank")
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
            raise ValueError(
                f"Evidence record {position} must have a positive integer rank."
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

        text = record.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                f"Evidence record {position} must contain non-empty source text."
            )

        evidence.append({
            "rank": rank,
            "score": score,
            "source": source,
            "chunk_id": chunk_id,
            "text": text,
        })

    return evidence
