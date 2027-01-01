"""Exact fraction arithmetic (mixed numbers, simplification, decimals)."""

import ast
import math
import re
from fractions import Fraction
from typing import Optional

from .parser import _MATH_RESULT_SUFFIX_RE, _parse_number, _text_result, _decimal
from .arithmetic import _UNARY_OPS, _BINARY_OPS

_MIXED_NUMBER_RE = re.compile(r"(?<![\d./])(\d+)\s+(\d+)\s*/\s*(\d+)(?![\d/])")
_FRACTION_SAFE_CHARS = re.compile(r"[0-9+\-*/().\s]+")


def _fractionize_mixed(expr: str) -> str:
    while True:
        updated = _MIXED_NUMBER_RE.sub(
            lambda m: f"(({int(m.group(1)) * int(m.group(3)) + int(m.group(2))})/{m.group(3)})",
            expr,
        )
        if updated == expr:
            return expr
        expr = updated


def _safe_eval_fraction(node: ast.AST) -> Fraction:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("unsupported constant")
        if isinstance(node.value, float) and not math.isfinite(node.value):
            raise ValueError("non-finite number")
        return Fraction(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_safe_eval_fraction(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _safe_eval_fraction(node.left)
        right = _safe_eval_fraction(node.right)
        if isinstance(node.op, (ast.Div, ast.Mod)) and right == 0:
            raise ZeroDivisionError("division by zero")
        if isinstance(node.op, ast.Pow):
            if right.denominator != 1 or abs(right) > 10:
                raise ValueError("unsupported exponent")
            value = left ** int(right)
        else:
            value = _BINARY_OPS[type(node.op)](left, right)
        if abs(value) > Fraction(10 ** 12):
            raise ValueError("result out of range")
        return value
    raise ValueError("unsupported expression")


def _solve_fraction(normalized: str, english: bool) -> Optional[dict]:
    expression = None
    suffix = _MATH_RESULT_SUFFIX_RE.match(normalized)
    if suffix:
        expression = suffix.group("expression")
    if expression is None:
        tail = re.match(
            rf"^(?P<expr>[0-9+\-*/().\s]+?)\s*"
            rf"(?:kesir|kesirli|kesir\s+işlemi|işlem|toplamı|toplam|sonucu|sonuç|"
            rf"değeri|nedir|hesapla|what\s+is|calculate|simplify)\b.*$",
            normalized,
        )
        if tail:
            expression = tail.group("expr")
    if expression is None and "/" in normalized and _FRACTION_SAFE_CHARS.fullmatch(normalized):
        expression = normalized
    if not expression or "/" not in expression or "." in expression or "," in expression:
        return None
    expression = _fractionize_mixed(expression.strip())
    if not _FRACTION_SAFE_CHARS.fullmatch(expression):
        return None
    try:
        value = _safe_eval_fraction(ast.parse(expression, mode="eval").body)
    except (SyntaxError, ValueError, TypeError, ZeroDivisionError, OverflowError):
        return None
    fraction_text = str(value)
    reason = f"{expression} = {fraction_text}"
    if value.denominator != 1:
        reason += f" ({float(value):g})"
    return _text_result(
        normalized, fraction_text, reason, english,
        {"expression": expression, "fraction": fraction_text,
         "decimal": float(value), "numerator": value.numerator,
         "denominator": value.denominator},
    )
