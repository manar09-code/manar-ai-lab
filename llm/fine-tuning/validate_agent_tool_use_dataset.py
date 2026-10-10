import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "llm" / "fine-tuning" / "datasets"
TRAIN_FILE = DATA_DIR / "agent_tool_use_train.jsonl"
VALIDATION_FILE = DATA_DIR / "agent_tool_use_validation.jsonl"

EXPECTED_FIRST_TOOL = {
    "calculator": "calculator",
    "rag_grounded": "rag_search",
    "rag_unknown": "rag_search",
    "multi_step": "rag_search",
}


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path.name}:{line_number}: invalid JSON: {exc}"
                ) from exc
    return rows


def get_tool_calls(row: dict) -> list[dict]:
    calls = []
    for message in row["messages"]:
        if message["role"] != "assistant":
            continue

        content = message["content"].strip()
        if not content.startswith("{"):
            continue

        try:
            payload = json.loads(content)
        except json.JSONDecodeError:
            continue

        if isinstance(payload, dict) and "tool" in payload:
            calls.append(payload)

    return calls


def validate_split(name: str, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"{name} split is empty")

    ids = set()
    categories = Counter()

    for row_index, row in enumerate(rows, start=1):
        example_id = row.get("id")
        category = row.get("category")
        messages = row.get("messages")

        if not isinstance(example_id, str) or not example_id:
            raise ValueError(f"{name} row {row_index}: missing id")
        if example_id in ids:
            raise ValueError(f"{name}: duplicate id {example_id}")
        ids.add(example_id)

        if not isinstance(category, str) or not category:
            raise ValueError(f"{name} row {row_index}: missing category")
        categories[category] += 1

        if not isinstance(messages, list) or len(messages) < 3:
            raise ValueError(f"{example_id}: expected a conversation with at least 3 messages")
        if messages[0].get("role") != "system":
            raise ValueError(f"{example_id}: first message must be system")
        if messages[-1].get("role") != "assistant":
            raise ValueError(f"{example_id}: final message must be assistant")

        for message_index, message in enumerate(messages, start=1):
            if message.get("role") not in {"system", "user", "assistant"}:
                raise ValueError(
                    f"{example_id}: unsupported role at message {message_index}"
                )
            if not isinstance(message.get("content"), str):
                raise ValueError(
                    f"{example_id}: non-string content at message {message_index}"
                )

        calls = get_tool_calls(row)
        called_tools = [call.get("tool") for call in calls]

        if category == "direct_answer" and called_tools:
            raise ValueError(f"{example_id}: direct answer unexpectedly calls a tool")

        expected = EXPECTED_FIRST_TOOL.get(category)
        if expected and (not called_tools or called_tools[0] != expected):
            raise ValueError(
                f"{example_id}: first tool should be {expected}, got {called_tools}"
            )

        if category == "multi_step" and called_tools != ["rag_search", "calculator"]:
            raise ValueError(
                f"{example_id}: multi-step sequence must be RAG then calculator; "
                f"got {called_tools}"
            )

        if category not in {
            "direct_answer", "calculator", "rag_grounded",
            "rag_unknown", "multi_step"
        }:
            raise ValueError(f"{example_id}: unknown category {category}")

    print(f"{name}: {len(rows)} examples")
    for category, count in sorted(categories.items()):
        print(f"  {category}: {count}")


def main() -> None:
    train_rows = load_jsonl(TRAIN_FILE)
    validation_rows = load_jsonl(VALIDATION_FILE)

    validate_split("train", train_rows)
    validate_split("validation", validation_rows)

    train_ids = {row["id"] for row in train_rows}
    validation_ids = {row["id"] for row in validation_rows}
    overlap = train_ids & validation_ids
    if overlap:
        raise ValueError(f"Train/validation ID overlap: {sorted(overlap)}")

    print(f"Total: {len(train_rows) + len(validation_rows)} examples")
    print("Dataset validation: PASS")


if __name__ == "__main__":
    main()
