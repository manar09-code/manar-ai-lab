import ast
import math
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

# The calculator is a small tool for agent tasks, not a general-purpose
# arbitrary-precision computing service. Bound inputs and outputs so a model
# cannot request work that consumes excessive CPU or memory.
MAX_EXPRESSION_LENGTH = 200
MAX_AST_NODES = 100
MAX_ABS_VALUE = 1_000_000_000_000
MAX_ABS_EXPONENT = 100


def _bounded_number(value):
    if type(value) not in (int, float):
        raise ValueError("Only real integer and floating-point values are supported.")

    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Non-finite numeric values are not supported.")

    if abs(value) > MAX_ABS_VALUE:
        raise ValueError(
            f"Numeric values must not exceed {MAX_ABS_VALUE} in absolute value."
        )

    return value


def calculate(expression: str) -> float:
    """Evaluate basic arithmetic with input, operation, and magnitude limits."""
    if not isinstance(expression, str):
        raise TypeError("expression must be a string")

    if not expression.strip():
        raise ValueError("expression must not be empty")

    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise ValueError(
            f"expression must not exceed {MAX_EXPRESSION_LENGTH} characters"
        )

    # Accept the common caret notation for exponentiation. The AST evaluator
    # still restricts the allowed syntax and bounds computationally risky work.
    normalized_expression = expression.replace("^", "**")

    try:
        tree = ast.parse(normalized_expression, mode="eval")
    except (SyntaxError, ValueError) as exc:
        raise ValueError("Invalid arithmetic expression") from exc

    if sum(1 for _ in ast.walk(tree)) > MAX_AST_NODES:
        raise ValueError(f"expression must not exceed {MAX_AST_NODES} syntax nodes")

    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return _bounded_number(node.value)

        if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
            result = OPERATORS[type(node.op)](evaluate(node.operand))
            return _bounded_number(result)

        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            left = evaluate(node.left)
            right = evaluate(node.right)

            if isinstance(node.op, ast.Pow) and abs(right) > MAX_ABS_EXPONENT:
                raise ValueError(
                    f"Exponent must not exceed {MAX_ABS_EXPONENT} in absolute value."
                )

            result = OPERATORS[type(node.op)](left, right)
            return _bounded_number(result)

        raise ValueError("Unsupported expression")

    return _bounded_number(evaluate(tree.body))


if __name__ == "__main__":
    tests = [
        "842 * 0.175",
        "(120 + 80) / 4",
        "2 ** 10",
    ]

    for expression in tests:
        print(f"{expression} = {calculate(expression)}")
