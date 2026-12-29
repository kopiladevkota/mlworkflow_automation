"""A tiny, safe formula language for features people ask for in chat.

`fare / (sibsp + parch + 1)` is parsed to a syntax tree, every node is checked
against an allow-list, and new pandas code is rendered from the tree. User text
is never passed to eval or exec.
"""

from __future__ import annotations

import ast
import re

from .util import AgentError

FUNCTIONS = {"log1p": "np.log1p", "abs": "np.abs", "sqrt": "np.sqrt"}
OPERATORS = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.Pow: "**",
    ast.Gt: ">",
    ast.Lt: "<",
    ast.GtE: ">=",
    ast.LtE: "<=",
    ast.Eq: "==",
}


def compile_formula(formula: str, columns: list[str]) -> tuple[str, list[str]]:
    """Return (pandas expression over `df`, columns used). Raises AgentError if anything is unusual."""
    if len(formula) > 300:
        raise AgentError("That formula is too long.")
    aliases: dict[str, str] = {}
    text = formula
    # Longest names first, so 'monthly charges' wins over 'charges'.
    for column in sorted(columns, key=len, reverse=True):
        alias = f"_c{len(aliases)}_"
        text, count = re.subn(rf"`{re.escape(column)}`|(?<![\w.]){re.escape(column)}(?!\w)", alias, text)
        if count:
            aliases[alias] = column
    try:
        tree = ast.parse(text.strip(), mode="eval").body
    except SyntaxError as error:
        raise AgentError(f"I could not read the formula '{formula}'. Try something like: fare / (parch + 1)") from error
    used: list[str] = []

    def render(node: ast.AST) -> str:
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            left, right = render(node.left), render(node.right)
            if isinstance(node.op, ast.Div):
                return f"safe_divide({left}, {right})"
            if isinstance(node.op, ast.Pow) and not (
                isinstance(node.right, ast.Constant) and abs(node.right.value) <= 4
            ):
                raise AgentError("Powers are limited to constants between -4 and 4.")
            return f"({left} {OPERATORS[type(node.op)]} {right})"
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in OPERATORS:
            return f"({render(node.left)} {OPERATORS[type(node.ops[0])]} {render(node.comparators[0])}).astype(float)"
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return f"(-{render(node.operand)})"
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return repr(node.value)
        if isinstance(node, ast.Name) and node.id in aliases:
            column = aliases[node.id]
            if column not in used:
                used.append(column)
            return f"df[{column!r}]"
        if isinstance(node, ast.Name):
            raise AgentError(f"There is no numeric column called '{node.id}'.")
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in FUNCTIONS
            and len(node.args) == 1
            and not node.keywords
        ):
            return f"{FUNCTIONS[node.func.id]}({render(node.args[0])})"
        raise AgentError("Formulas can use columns, numbers, + - * / **, comparisons, log1p, sqrt and abs.")

    code = render(tree)
    if not used:
        raise AgentError("The formula does not use any column from this table.")
    return code, used
