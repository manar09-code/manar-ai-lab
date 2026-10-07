from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    function: Callable[..., Any]

    def execute(self, **kwargs):
        return self.function(**kwargs)


class ToolRegistry:
    def __init__(self):
        self._tools = {}

    def register(self, tool: Tool):
        if tool.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.name}")

        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"Unknown tool: {name}")

        return self._tools[name]

    def list_tools(self):
        return list(self._tools.values())

    def execute(self, name: str, **kwargs):
        tool = self.get(name)

        parameters = tool.parameters.get("properties", {})
        required = tool.parameters.get("required", [])

        for field in required:
            if field not in kwargs:
                raise ValueError(
                    f"Missing required argument: {field}"
                )

        allowed = set(parameters)

        unexpected = set(kwargs) - allowed
        if unexpected:
            raise ValueError(
                f"Unexpected arguments: {sorted(unexpected)}"
            )

        for field, value in kwargs.items():
            schema = parameters.get(field, {})

            expected_type = schema.get("type")

            if expected_type == "string" and not isinstance(value, str):
                raise TypeError(
                    f"Argument '{field}' must be a string"
                )

            if expected_type == "integer" and (
                isinstance(value, bool) or not isinstance(value, int)
            ):
                raise TypeError(
                    f"Argument '{field}' must be an integer"
                )

        if name == "rag_search":
            top_k = kwargs.get("top_k", 3)

            if not 1 <= top_k <= 5:
                raise ValueError(
                    "rag_search top_k must be between 1 and 5"
                )

        return tool.execute(**kwargs)
