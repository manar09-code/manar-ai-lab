from agents.core.tool_registry import Tool, ToolRegistry
from agents.tools.calculator import calculate
from agents.tools.rag_search import search_knowledge_base


def create_registry():
    registry = ToolRegistry()

    registry.register(
        Tool(
            name="calculator",
            description="Evaluate a basic arithmetic expression.",
            parameters={
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Arithmetic expression to evaluate.",
                    }
                },
                "required": ["expression"],
            },
            function=calculate,
        )
    )

    registry.register(
        Tool(
            name="rag_search",
            description="Search the internal technical knowledge base for relevant information.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Technical question or search query.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of relevant chunks to retrieve.",
                        "default": 3,
                    },
                },
                "required": ["query"],
            },
            function=search_knowledge_base,
        )
    )

    return registry


if __name__ == "__main__":
    registry = create_registry()

    for tool in registry.list_tools():
        print(f"Tool: {tool.name}")
        print(f"Description: {tool.description}")

    print("Result:", registry.execute("calculator", expression="842 * 0.175"))
