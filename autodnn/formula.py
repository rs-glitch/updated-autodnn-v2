"""
Formulas such as ``water / (cement + [fly ash])``.

Only arithmetic, comparisons and the functions below are accepted, so a formula
cannot run code. Names with spaces or symbols go in square brackets.

The text is parsed with ``ast`` and every node is checked against a short list
of allowed kinds. Evaluation then walks the same tree with numpy; ``eval`` is
never called.
"""

from __future__ import annotations

import ast
import re
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

FUNCTIONS = {
    "log": np.log, "log10": np.log10, "exp": np.exp, "sqrt": np.sqrt, "abs": np.abs,
    "sin": np.sin, "cos": np.cos, "tan": np.tan, "round": np.round,
    "min": np.minimum, "max": np.maximum, "where": np.where,
}
_ARITY = {"min": 2, "max": 2, "where": 3}     # every other function takes one value
_BINARY = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide,
           ast.Pow: np.power, ast.Mod: np.mod}
_COMPARE = {ast.Gt: np.greater, ast.GtE: np.greater_equal, ast.Lt: np.less, ast.LtE: np.less_equal,
            ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b}


def parse(text: str, columns: List[str]) -> Tuple[ast.AST, Dict[str, str], List[str]]:
    """The checked syntax tree, its placeholder names, and the columns it uses."""
    names: Dict[str, str] = {}

    def bracket(match):
        key = f"col_{len(names)}_"
        names[key] = match.group(1).strip()
        return key
    # Bracketed names become placeholders such as col_0_, which Python can parse
    # as names, and ^ becomes ** because people write powers that way (in Python
    # ^ is exclusive or). Quoted text is left alone, so a bracket inside it is not
    # taken for a column.
    parts = re.split(r"('[^']*'|\"[^\"]*\")", text)
    source = "".join(part if i % 2 else re.sub(r"\[([^\]]+)\]", bracket, part).replace("^", "**")
                     for i, part in enumerate(parts))
    # A length limit keeps parsing cheap; deep nesting is caught separately below.
    if len(source) > 2000:
        raise ValueError("This formula is too long.")
    try:
        tree = ast.parse(source.strip(), mode="eval").body
    except SyntaxError:
        raise ValueError("This formula is incomplete or has a stray symbol.") from None
    except (MemoryError, RecursionError):
        raise ValueError("This formula is nested too deeply.") from None
    used: List[str] = []

    # Anything not matched below is refused, including attribute access, indexing,
    # lambdas, keyword arguments and calls to anything other than a bare name in
    # FUNCTIONS. That is what stops a formula reaching Python objects.
    def check(node):
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            check(node.left), check(node.right)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd, ast.Not)):
            check(node.operand)
        elif isinstance(node, ast.BoolOp):
            [check(v) for v in node.values]
        elif isinstance(node, ast.Compare) and all(type(op) in _COMPARE for op in node.ops):
            [check(v) for v in (node.left, *node.comparators)]
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name = node.func.id
            if name not in FUNCTIONS:
                raise ValueError(f"There is no function called {name}. Use {', '.join(FUNCTIONS)}.")
            if len(node.args) != _ARITY.get(name, 1):
                raise ValueError(f"{name} takes {_ARITY.get(name, 1)} value(s).")
            [check(a) for a in node.args]
        elif isinstance(node, ast.Name):
            column = names.get(node.id, node.id)
            if column not in columns:
                raise ValueError(f"There is no column called {column}. "
                                 "Put names with spaces or symbols in [square brackets].")
            if column not in used:
                used.append(column)
        elif not (isinstance(node, ast.Constant) and isinstance(node.value, (int, float, str))):
            raise ValueError("Only arithmetic, comparisons and the listed functions can be used.")
    try:
        check(tree)
    except RecursionError:
        raise ValueError("This formula is nested too deeply.") from None
    if not used:
        raise ValueError("Use at least one column in the formula.")
    return tree, names, used


def evaluate(text: str, df: pd.DataFrame) -> pd.Series:
    """The formula's value for every row of `df`. Division by zero and similar give inf or NaN, not errors."""
    tree, names, _ = parse(text, list(df.columns))

    def run(node):
        if isinstance(node, ast.Constant):
            # Numbers become floats so numpy's integer rules (no negative powers,
            # silent overflow) never apply.
            return float(node.value) if isinstance(node.value, (int, float)) else node.value
        if isinstance(node, ast.Name):
            return df[names.get(node.id, node.id)].to_numpy()
        if isinstance(node, ast.BinOp):
            return _BINARY[type(node.op)](run(node.left), run(node.right))
        if isinstance(node, ast.UnaryOp):
            value = run(node.operand)
            return np.logical_not(value) if isinstance(node.op, ast.Not) else (
                -value if isinstance(node.op, ast.USub) else value)
        if isinstance(node, ast.BoolOp):
            combine = np.logical_and if isinstance(node.op, ast.And) else np.logical_or
            return combine.reduce([run(v) for v in node.values])
        if isinstance(node, ast.Compare):
            # A chain such as 1 < x < 5 holds where every link holds, as in Python.
            values = [run(v) for v in (node.left, *node.comparators)]
            return np.logical_and.reduce([_COMPARE[type(op)](a, b)
                                          for op, a, b in zip(node.ops, values, values[1:])])
        return FUNCTIONS[node.func.id](*[run(a) for a in node.args])
    try:
        with np.errstate(all="ignore"):
            result = np.broadcast_to(run(tree), len(df))
    except TypeError:
        raise ValueError("This formula mixes text with arithmetic.") from None
    return pd.Series(result, index=df.index)
