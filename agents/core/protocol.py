import json


def parse_tool_call(text: str):
    """Extract a valid JSON tool call from model output."""

    text = text.strip()

    if not text:
        return None

    decoder = json.JSONDecoder()

    for index, char in enumerate(text):
        if char != "{":
            continue

        try:
            payload, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue

        if not isinstance(payload, dict):
            continue

        if "tool" not in payload or "arguments" not in payload:
            continue

        if not isinstance(payload["tool"], str):
            continue

        if not isinstance(payload["arguments"], dict):
            continue

        return payload

    return None


def format_tool_result(tool_name: str, result):
    """Format a tool result for the model."""

    return json.dumps(
        {
            "tool": tool_name,
            "result": result,
        },
        ensure_ascii=False,
    )
