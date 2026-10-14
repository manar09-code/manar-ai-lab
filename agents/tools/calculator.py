import ast
import operator


OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def calculate(expression: str) -> float:
    """Safely evaluate a basic arithmetic expression."""

    def evaluate(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value

        if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](evaluate(node.operand))

        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            left = evaluate(node.left)
            right = evaluate(node.right)
            return OPERATORS[type(node.op)](left, right)

        raise ValueError("Unsupported expression")

    if not isinstance(expression, str):
        raise TypeError("expression must be a string")

    # Accept the common caret notation for exponentiation.
    # The AST evaluator below still restricts which expressions can execute.
    normalized_expression = expression.replace("^", "**")
    tree = ast.parse(normalized_expression, mode="eval")
    return evaluate(tree.body)


if __name__ == "__main__":
    tests = [
        "842 * 0.175",
        "(120 + 80) / 4",
        "2 ** 10",
    ]

    for expression in tests:
        print(f"{expression} = {calculate(expression)}")
