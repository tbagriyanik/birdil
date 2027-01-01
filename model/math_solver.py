"""Safe, deterministic arithmetic solver for yes/no statements.

The classifier is not a calculator. This module handles simple arithmetic
before text is sent to the Transformer, without using eval().
"""

import ast
import math
import operator
import re
from typing import Optional


_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_EQUALITY_RE = re.compile(
    r"^(?P<left>[0-9+\-*/().\s×÷^]+?)\s*(?:=|==|\*|eşittir|equal\s+to)\s*"
    r"(?P<right>-?(?:\d+(?:\.\d+)?|\.\d+))\s*$",
    re.IGNORECASE,
)
# Pattern: "a op b c" without equals sign, e.g. "2-3 1 mi", "2*3 5 mi"
_MATH_NO_EQ_RE = re.compile(
    r"^(?P<left>[0-9+\-*/().\s×÷^]+?)\s+"
    r"(?P<right>-?(?:\d+(?:\.\d+)?|\.\d+))\s*$",
    re.IGNORECASE,
)


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        value = float(node.value)
        if not math.isfinite(value):
            raise ValueError("non-finite number")
        return value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_safe_eval(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left, right = _safe_eval(node.left), _safe_eval(node.right)
        if isinstance(node.op, (ast.Div, ast.Mod)) and right == 0:
            raise ZeroDivisionError("division by zero")
        if isinstance(node.op, ast.Pow) and abs(right) > 10:
            raise ValueError("exponent too large")
        value = _BINARY_OPS[type(node.op)](left, right)
        if not math.isfinite(value) or abs(value) > 1e15:
            raise ValueError("result out of range")
        return value
    raise ValueError("unsupported expression")


def _parse_number(value: str) -> float:
    return float(value.replace(",", "."))


def solve_math_text(text: str) -> Optional[dict]:
    """Return a deterministic classification for an arithmetic statement.

    Returns None when the text is not clearly a yes/no arithmetic statement.
    """
    raw = str(text).strip().rstrip("?!.")
    normalized = (raw.lower().replace("×", "*").replace("÷", "/")
                  .replace("^", "**"))
    normalized = re.sub(r"\b(is|mi|mı|mu|mü|midir|mıdır|mudur|müdür)\b", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    match = _EQUALITY_RE.match(normalized)
    if not match:
        # Try the "a op b c" pattern without equals sign
        match = _MATH_NO_EQ_RE.match(normalized)
        if not match:
            return None

    left_text = match.group("left").strip()
    right_text = match.group("right").strip()
    probs = [0.0, 0.0, 0.0]
    try:
        tree = ast.parse(left_text, mode="eval")
        calculated = _safe_eval(tree.body)
        expected = _parse_number(right_text)
        correct = math.isclose(calculated, expected, rel_tol=1e-9, abs_tol=1e-9)
        label_id = 0 if correct else 1
        probs[label_id] = 1.0
        return {
            "label_id": label_id,
            "label": "evet/yes" if correct else "hayır/no",
            "confidence": 1.0,
            "below_threshold": False,
            "probs": [{"id": i, "name": n, "prob": probs[i]}
                      for i, n in enumerate(("evet/yes", "hayır/no", "bilmiyorum/unsure"))],
            "reason": f"{calculated:g} = {expected:g}" if correct else f"{calculated:g} ≠ {expected:g}",
            "math": True,
        }
    except (SyntaxError, ValueError, TypeError, ZeroDivisionError, OverflowError):
        probs[2] = 1.0
        return {
            "label_id": 2,
            "label": "bilmiyorum/unsure",
            "confidence": 1.0,
            "below_threshold": False,
            "probs": [{"id": i, "name": n, "prob": probs[i]}
                      for i, n in enumerate(("evet/yes", "hayır/no", "bilmiyorum/unsure"))],
            "reason": "Geçersiz veya çözülemeyen matematik işlemi",
            "math": True,
        }
