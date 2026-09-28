import json


def parse_tool_call(text: str):
    """Extract a JSON tool call from model output."""

    text = text.strip()

    if not text.startswith("{") or not text.endswith("}"):
        return None

    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None

    if not isinstance(payload, dict):
        return None

    if "tool" not in payload or "arguments" not in payload:
        return None

    if not isinstance(payload["tool"], str):
        return None

    if not isinstance(payload["arguments"], dict):
        return None

    return payload


def format_tool_result(tool_name: str, result):
    """Format a tool result for the model."""

    return json.dumps(
        {
            "tool": tool_name,
            "result": result,
        },
        ensure_ascii=False,
    )
