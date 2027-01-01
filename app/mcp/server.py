from datetime import datetime
from zoneinfo import ZoneInfo
from mcp.server.fastmcp import FastMCP
import ast
import operator

mcp = FastMCP("Adaptive AI Tools")


# Safe arithmetic operations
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


def safe_calculate(expression):

    def evaluate(node):

        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return node.value
            raise ValueError("Only numbers are allowed.")

        if isinstance(node, ast.BinOp):
            operation = OPERATORS.get(type(node.op))

            if operation is None:
                raise ValueError("Unsupported operation.")

            if isinstance(node.op, ast.Pow):
                if abs(evaluate(node.right)) > 10:
                    raise ValueError("Exponent is too large.")

            return operation(
                evaluate(node.left),
                evaluate(node.right),
            )

        if isinstance(node, ast.UnaryOp):
            operation = OPERATORS.get(type(node.op))

            if operation is None:
                raise ValueError("Unsupported operation.")

            return operation(evaluate(node.operand))

        raise ValueError("Invalid mathematical expression.")

    if len(expression) > 200:
        raise ValueError("Expression is too long.")

    tree = ast.parse(expression, mode="eval")
    return evaluate(tree.body)


@mcp.tool()
def calculator(expression: str) -> str:
    """Calculate a mathematical expression safely."""

    try:
        result = safe_calculate(expression)
        return str(result)

    except Exception as error:
        return f"Calculation error: {error}"


@mcp.tool()
def get_current_time(timezone_name: str = "Asia/Kolkata") -> str:
    """Get the current date and time in a specified timezone."""

    try:
        current = datetime.now(ZoneInfo(timezone_name))
        return current.isoformat()

    except Exception as error:
        return f"Time error: {error}"


if __name__ == "__main__":
    mcp.run(transport="stdio")
