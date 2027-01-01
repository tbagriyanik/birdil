"""Linear and quadratic equations in a single variable."""

import ast
import math
import re
from typing import Optional

from .parser import _parse_number, _text_result, _decimal
from .arithmetic import _UNARY_OPS, _BINARY_OPS, _MATH_CONSTANTS

_EQUATION_VAR_RE = re.compile(r"(?<![a-z0-9_])([xyz])(?![a-z0-9_])", re.IGNORECASE)


def _eval_with_var(node: ast.AST, var: str, x: float) -> float:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("unsupported constant")
        value = float(node.value)
        if not math.isfinite(value):
            raise ValueError("non-finite number")
        return value
    if isinstance(node, ast.Name):
        if node.id.lower() == var:
            return float(x)
        if node.id.lower() in _MATH_CONSTANTS:
            return _MATH_CONSTANTS[node.id.lower()]
        raise ValueError("unknown name")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_with_var(node.operand, var, x))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _eval_with_var(node.left, var, x)
        right = _eval_with_var(node.right, var, x)
        if isinstance(node.op, (ast.Div, ast.Mod)) and right == 0:
            raise ZeroDivisionError("division by zero")
        if isinstance(node.op, ast.Pow):
            if abs(right) > 10:
                raise ValueError("exponent too large")
        value = _BINARY_OPS[type(node.op)](left, right)
        if not math.isfinite(value) or abs(value) > 1e12:
            raise ValueError("result out of range")
        return value
    raise ValueError("unsupported expression")


def _prepare_equation_side(expr: str) -> str:
    expr = re.sub(r"(\d)\s*([xyz])", r"\1*\2", expr)
    expr = re.sub(r"([xyz])\s*(\d)", r"\1*\2", expr)
    expr = re.sub(r"(?<=[\d)x-z])\s*(?=[(x-z])", "*", expr)
    expr = re.sub(r"\)\s*\(", ")*(", expr)
    return expr


def _parse_side(expr: str, var: str, drop_leading: bool):
    tokens = expr.split()
    for i in range(len(tokens)):
        candidate = " ".join(tokens[i:] if drop_leading else tokens[:len(tokens) - i])
        if not candidate:
            return None
        try:
            return ast.parse(candidate, mode="eval")
        except SyntaxError:
            continue
    return None


def _solve_equation(normalized: str, english: bool) -> Optional[dict]:
    if "=" not in normalized:
        return None
    left_raw, _, right_raw = normalized.partition("=")
    right_raw = right_raw.lstrip("=").strip()
    left_expr = _prepare_equation_side(left_raw.strip())
    right_expr = _prepare_equation_side(right_raw)
    var_match = _EQUATION_VAR_RE.search(left_expr + " " + right_expr)
    if not var_match:
        return None
    var = var_match.group(1).lower()
    left_tree = _parse_side(left_expr, var, drop_leading=True)
    right_tree = _parse_side(right_expr, var, drop_leading=False)
    if left_tree is None or right_tree is None:
        return None
    try:
        values = [
            _eval_with_var(left_tree.body, var, x) - _eval_with_var(right_tree.body, var, x)
            for x in (0.0, 1.0, 2.0, 3.0, 4.0)
        ]
    except (ValueError, ZeroDivisionError, OverflowError):
        return None
    v0, v1, v2, v3, v4 = values
    a = (v2 - 2 * v1 + v0) / 2
    b = (v1 - v0) - a
    c = v0
    scale = max(1.0, abs(v3), abs(v4))
    if abs(v3 - (c + 3 * b + 9 * a)) > 1e-6 * scale or \
            abs(v4 - (c + 4 * b + 16 * a)) > 1e-6 * scale:
        return None
    eps = 1e-9
    if abs(a) <= eps:
        if abs(b) <= eps:
            return None
        roots = [-c / b]
    else:
        discriminant = b * b - 4 * a * c
        if discriminant < -eps:
            return _text_result(
                normalized, "Gerçek kök yok" if not english else "No real roots",
                f"{var}² discriminantı negatif: {discriminant:g}", english,
                {"variable": var, "roots": [], "discriminant": discriminant},
            )
        if abs(discriminant) <= eps:
            roots = [-b / (2 * a)]
        else:
            root = math.sqrt(discriminant)
            roots = sorted([(-b - root) / (2 * a), (-b + root) / (2 * a)])
    if len(roots) == 1:
        answer = f"{var} = {roots[0]:g}"
    else:
        answer = f"{var}₁ = {roots[0]:g}, {var}₂ = {roots[1]:g}"
    return _text_result(
        normalized, answer,
        f"{normalized} → {answer}", english,
        {"variable": var, "roots": roots, "coefficients": [a, b, c]},
    )
