"""Arithmetic expression evaluation, number lists, number properties,
ratios, discounts, price changes and clock arithmetic."""

import ast
import math
import operator
import random
import re
from fractions import Fraction

from .parser import (
    _NUM_PATTERN, _NUM_TOKEN_RE, _claim_expected, _bool_result,
    _decimal, _parse_number, _text_result,
)

_MATH_FUNCTIONS = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "sqrt": math.sqrt,
    "abs": abs,
    "floor": math.floor,
    "ceil": math.ceil,
    "round": round,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "random": random.uniform,
}
_MATH_CONSTANTS = {"pi": math.pi, "e": math.e}
_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}

_LIST_NUM_RE = re.compile(_NUM_PATTERN)
# Turkish case/possessive suffixes so stems like "ortalama" also match
# "ortalaması/ortalamaları"; "farklı" is excluded because "-lı" is not listed.
_OP_SUFFIX = (
    r"(?:[ıiuü]|s[ıiuü]|y[ıiuü]|nın|nin|nun|nün|ın|in|un|ün|sı|si|su|sü|"
    r"yı|yi|yu|yü|da|de|ta|te|dan|den|a|e|ler|lar|dır|dir|dur|dür|"
    r"tı|ti|tu|tü|yım|yim|yum|yüm|nız|niz|nuz|nüz|mız|miz|muz|müz|"
    r"sınız|siniz|sunuz|sünüz)"
)
_LIST_OPS = [
    ("ortalama", "average"), ("average", "average"),
    ("toplam", "sum"), ("sum", "sum"),
    ("fark", "difference"), ("difference", "difference"),
    ("çarpım", "product"), ("product", "product"),
    ("en küçük", "min"), ("minimum", "min"), ("smallest", "min"),
    ("en büyük", "max"), ("maximum", "max"), ("largest", "max"),
    ("ortanca", "median"), ("median", "median"),
]

_PROP_PATTERNS = [
    ("square", re.compile(r"\bkaresi\b|\bsquared\b|square\s+of\b", re.I)),
    ("cube", re.compile(r"\bküpü\b|\bküp\b|\bcubed\b|cube\s+of\b", re.I)),
    ("sqrt", re.compile(r"karekök|square\s+root", re.I)),
    ("factorial", re.compile(r"faktöriyel|factorial", re.I)),
]
_FRACTION_WORDS = [
    (re.compile(r"yarısı|yarım|half\s+of", re.I), Fraction(1, 2)),
    (re.compile(r"çeyreği|çeyrek|quarter\s+of", re.I), Fraction(1, 4)),
    (re.compile(r"üçte\s+birisi|üçte\s+biri|third\s+of", re.I), Fraction(1, 3)),
    (re.compile(r"dörde\s+biri|dörtte\s+biri|fourth\s+of", re.I), Fraction(1, 4)),
    (re.compile(r"beşte\s+biri|fifth\s+of", re.I), Fraction(1, 5)),
    (re.compile(r"altıda\s+biri|sixth\s+of", re.I), Fraction(1, 6)),
    (re.compile(r"onda\s+biri|tenth\s+of", re.I), Fraction(1, 10)),
    (re.compile(r"yirmide\s+biri|twentieth\s+of", re.I), Fraction(1, 20)),
]
_GCD_LCM_RE = re.compile(
    r"(ebob|ekok|ortak\s+bölen|ortak\s+kat|en\s+büyük\s+ortak\s+bölen|"
    r"en\s+küçük\s+ortak\s+kat|gcd|lcm|greatest\s+common\s+divisor|"
    r"least\s+common\s+multiple)", re.I)

_PROPORTION_RE = re.compile(
    rf"({_NUM_PATTERN})\s*:\s*({_NUM_PATTERN})\s*=\s*({_NUM_PATTERN}|[a-z?]+)\s*:\s*"
    rf"({_NUM_PATTERN}|[a-z?]+)", re.I)
_RATIO_SPLIT_RE = re.compile(
    rf"({_NUM_PATTERN})[^0-9]{{0,25}}?({_NUM_PATTERN})\s*:\s*({_NUM_PATTERN})\s*"
    rf"oran(?:ında|inda|ına|ina)?", re.I)
_RATIO_SPLIT_RE2 = re.compile(
    rf"({_NUM_PATTERN})\s*:\s*({_NUM_PATTERN})\s*oran(?:ında|inda|ına|ina)?"
    rf"[^0-9]{{0,25}}?({_NUM_PATTERN})", re.I)
_DISCOUNT_RE = re.compile(
    rf"(?:(?P<pct1>{_NUM_PATTERN})\s*%|%\s*(?P<pct2>{_NUM_PATTERN}))\s*"
    rf"(?P<kind>indirim|iskonto|zam|artış|artis|azalış|azalis|"
    rf"indirimli|zamlı|zamli|discount|increase|decrease|markup)", re.I)
_TIME_RE = re.compile(r"(\d{1,2})[:.](\d{2})")


def _op_pattern(keyword: str) -> "re.Pattern":
    # Turkish k->g softening: "büyük" becomes "büyüğü", "küçük" -> "küçüğü".
    stem = keyword[:-1] + "[kğ]" if keyword.endswith("k") else keyword
    return re.compile(rf"\b{stem}(?:{_OP_SUFFIX})*\b", re.I)


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, complex)):
        value = float(node.value)
        if not math.isfinite(value):
            raise ValueError("non-finite number")
        return value
    if isinstance(node, ast.Name) and node.id.lower() in _MATH_CONSTANTS:
        return _MATH_CONSTANTS[node.id.lower()]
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
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        function = _MATH_FUNCTIONS.get(node.func.id.lower())
        if function is None or node.keywords:
            raise ValueError("unsupported function")
        function_name = node.func.id.lower()
        min_args = 2 if function_name == "random" else 1
        if len(node.args) < min_args or len(node.args) > 2:
            raise ValueError("wrong number of arguments")
        arguments = [_safe_eval(arg) for arg in node.args]
        if function_name == "random":
            low, high = arguments
            if low > high:
                raise ValueError("random lower bound exceeds upper bound")
            value = float(function(low, high))
            if not math.isfinite(value) or abs(value) > 1e15:
                raise ValueError("result out of range")
            return value
        if len(arguments) == 2 and function_name != "round":
            raise ValueError("function accepts one argument")
        if function_name == "round" and len(arguments) == 2:
            return float(round(arguments[0], int(arguments[1])))
        argument = arguments[0]
        value = float(function(argument))
        if not math.isfinite(value) or abs(value) > 1e15:
            raise ValueError("result out of range")
        return value
    raise ValueError("unsupported expression")


_TRIG_CALL_RE = re.compile(r"\b(sin|cos|tan)\s*\(([^()]*)\)", re.IGNORECASE)
_DEGREE_UNIT_RE = re.compile(r"(derece|degrees?|deg\b|°)", re.IGNORECASE)
_PLAIN_NUMERIC_EXPR_RE = re.compile(
    r"^[\d\s+\-*/().,×÷]+$")


def _strip_degree_units(argument: str) -> str:
    cleaned = re.sub(r"\s*(?:derece|degrees?|deg)\b\.?", "", argument,
                     flags=re.IGNORECASE)
    cleaned = cleaned.replace("°", "").strip()
    return re.sub(r"\s+", " ", cleaned)


def _trig_argument_is_degrees(argument: str) -> bool:
    if _DEGREE_UNIT_RE.search(argument):
        return True
    # pi/e expressions are radians by convention (e.g. sin(pi / 2)).
    if re.search(r"\b(pi|π|e)\b", argument, re.IGNORECASE):
        return False
    normalized = (argument.replace("×", "*").replace("÷", "/")
                   .replace(",", "."))
    if not _PLAIN_NUMERIC_EXPR_RE.fullmatch(normalized):
        return False
    # Decimals are treated as radians unless an explicit unit was given; this
    # keeps sin(1.5708) working while sin(90) is read as 90 degrees.
    if "." in normalized:
        return False
    return True


def _apply_trig_degrees(expression: str) -> str:
    """Convert plain-number sin/cos/tan arguments from degrees to radians.

    The app receives "sin(90) = 1" from users who mean degrees, while
    "sin(pi / 2)" and decimal radian values stay in radians.
    """

    def replace(match: re.Match) -> str:
        name, argument = match.group(1), match.group(2)
        if _trig_argument_is_degrees(argument):
            argument = _strip_degree_units(argument)
            argument = f"({argument} * pi / 180)"
        return f"{name}({argument})"

    previous = None
    while previous != expression:
        previous = expression
        expression = _TRIG_CALL_RE.sub(replace, expression)
    return expression


def _list_value(kind: str, numbers: list) -> float:
    if kind == "average":
        return sum(numbers) / len(numbers)
    if kind == "sum":
        return sum(numbers)
    if kind == "difference":
        return numbers[0] - numbers[1]
    if kind == "product":
        result = 1.0
        for value in numbers:
            result *= value
        return result
    if kind == "min":
        return min(numbers)
    if kind == "max":
        return max(numbers)
    if kind == "median":
        ordered = sorted(numbers)
        mid = len(ordered) // 2
        if len(ordered) % 2:
            return ordered[mid]
        return (ordered[mid - 1] + ordered[mid]) / 2
    raise ValueError(kind)


def _solve_number_list(normalized: str, english: bool) -> Optional[dict]:
    kind = None
    for keyword, candidate in _LIST_OPS:
        if _op_pattern(keyword).search(normalized):
            kind = candidate
            break
    if kind is None:
        return None
    if not re.search(r"sayı|number|,|\bile\b|\bile\b|\band\b|\bve\b|"
                     r"ortalama|average|toplam|sum|fark|difference|"
                     r"çarpım|product|en küçük|en büyük|ortanca|median",
                     normalized):
        return None
    numbers = [_parse_number(n) for n in _LIST_NUM_RE.findall(normalized)]
    if len(numbers) < 2:
        return None
    # Claim form: "... ortalaması 5 midir?" -> yes/no comparison.
    claim = _claim_expected(normalized)
    operands = numbers
    if claim is not None:
        operands = numbers[:-1]
    if len(operands) < 2:
        return None
    try:
        value = _list_value(kind, operands)
    except (ValueError, ZeroDivisionError):
        return None
    if not math.isfinite(value):
        return None
    if claim is not None:
        correct = math.isclose(value, claim, rel_tol=1e-9, abs_tol=1e-9)
        return _bool_result(
            correct, f"{_decimal(value)} {'=' if correct else '≠'} {_decimal(claim)}",
            english, {"numbers": operands, "operation": kind,
                      "expected": claim})
    return _text_result(
        normalized, _decimal(value),
        f"{kind}: {_decimal(value)}" if english
        else f"{kind}: {_decimal(value)}", english,
        {"numbers": operands, "operation": kind})


def _solve_number_properties(normalized: str, english: bool) -> Optional[dict]:
    numbers = [_parse_number(n) for n in _LIST_NUM_RE.findall(normalized)]
    claim = _claim_expected(normalized)

    # gcd / lcm need exactly two operands.
    if _GCD_LCM_RE.search(normalized):
        operands = numbers[:-1] if claim is not None else numbers
        if len(operands) >= 2:
            a, b = int(operands[0]), int(operands[1])
            if a == 0 or b == 0:
                return None
            is_lcm = bool(re.search(r"ekok|lcm|ortak\s+kat|least\s+common", normalized, re.I))
            value = math.lcm(abs(a), abs(b)) if is_lcm else math.gcd(abs(a), abs(b))
            label = "EKOK" if is_lcm else "EBOB"
            if claim is not None:
                correct = value == int(claim)
                return _bool_result(
                    correct, f"{label}({a},{b})={value}", english,
                    {"a": a, "b": b, "operation": label.lower()})
            return _text_result(normalized, str(value),
                                f"{label}({a},{b})={value}", english,
                                {"a": a, "b": b, "operation": label.lower()})
        return None

    # Fraction-of-number words: "100'ün yarısı", "half of 100".
    for pattern, fraction in _FRACTION_WORDS:
        if pattern.search(normalized):
            operands = numbers[:-1] if claim is not None else numbers
            if len(operands) >= 1:
                value = Fraction(str(operands[0])) * fraction
                result = float(value)
                shown = (f"{value.numerator}/{value.denominator}"
                         if value.denominator != 1 else _decimal(result))
                if claim is not None:
                    correct = math.isclose(result, claim, rel_tol=1e-9,
                                           abs_tol=1e-9)
                    return _bool_result(
                        correct, f"{_decimal(result)} {'=' if correct else '≠'} {_decimal(claim)}",
                        english, {"numbers": operands, "fraction": str(fraction)})
                return _text_result(normalized, shown,
                                    f"{_decimal(operands[0])} × {fraction}",
                                    english,
                                    {"numbers": operands,
                                     "fraction": str(fraction)})

    # Powers / roots / factorial on a single number.
    for prop, pattern in _PROP_PATTERNS:
        if not pattern.search(normalized):
            continue
        operands = numbers[:-1] if claim is not None else numbers
        if len(operands) < 1:
            return None
        base = operands[0]
        try:
            if prop == "square":
                value = base * base
            elif prop == "cube":
                value = base ** 3
            elif prop == "sqrt":
                if base < 0:
                    return None
                value = math.sqrt(base)
            else:  # factorial
                if base < 0 or base != int(base) or base > 20:
                    return None
                value = float(math.factorial(int(base)))
        except (ValueError, OverflowError):
            return None
        if not math.isfinite(value):
            return None
        if claim is not None:
            correct = math.isclose(value, claim, rel_tol=1e-9, abs_tol=1e-9)
            return _bool_result(
                correct, f"{_decimal(value)} {'=' if correct else '≠'} {_decimal(claim)}",
                english, {"base": base, "property": prop})
        return _text_result(normalized, _decimal(value),
                            f"{prop}({_decimal(base)})={_decimal(value)}",
                            english, {"base": base, "property": prop})
    return None


def _solve_ratio_discount_time(normalized: str, english: bool) -> Optional[dict]:
    # --- proportion: "2:3 = 4:x" or "2:3 = x:6" --------------------------
    prop = _PROPORTION_RE.search(normalized)
    if prop:
        try:
            a = _parse_number(prop.group(1))
            b = _parse_number(prop.group(2))
            c_raw, d_raw = prop.group(3), prop.group(4)
            c_unknown = not re.fullmatch(_NUM_PATTERN, c_raw)
            d_unknown = not re.fullmatch(_NUM_PATTERN, d_raw)
            if c_unknown == d_unknown:
                return None
            if d_unknown:
                c = _parse_number(c_raw)
                value = b * c / a if a else None
            else:
                d = _parse_number(d_raw)
                value = a * d / b if b else None
            if value is None or not math.isfinite(value):
                return None
            return _text_result(
                normalized, _decimal(value),
                f"{prop.group(1)}:{prop.group(2)} = {prop.group(3)}:{_decimal(value)}",
                english, {"a": a, "b": b, "operation": "proportion"})
        except (ValueError, ZeroDivisionError):
            return None

    # --- "X'i Y:Z oranında paylaş" / "Y:Z oranında X'i paylaş" ------------
    split = _RATIO_SPLIT_RE.search(normalized)
    if split:
        try:
            total = _parse_number(split.group(1))
            a = _parse_number(split.group(2))
            b = _parse_number(split.group(3))
        except ValueError:
            return None
        if a + b == 0:
            return None
        first = total * a / (a + b)
        second = total * b / (a + b)
        return _text_result(
            normalized, f"{_decimal(first)} / {_decimal(second)}",
            f"{_decimal(total)} → {_decimal(first)} + {_decimal(second)}",
            english, {"total": total, "a": a, "b": b,
                      "parts": [first, second], "operation": "ratio_split"})
    split = _RATIO_SPLIT_RE2.search(normalized)
    if split:
        try:
            a = _parse_number(split.group(1))
            b = _parse_number(split.group(2))
            total = _parse_number(split.group(3))
        except ValueError:
            return None
        if a + b == 0:
            return None
        first = total * a / (a + b)
        second = total * b / (a + b)
        return _text_result(
            normalized, f"{_decimal(first)} / {_decimal(second)}",
            f"{_decimal(total)} → {_decimal(first)} + {_decimal(second)}",
            english, {"total": total, "a": a, "b": b,
                      "parts": [first, second], "operation": "ratio_split"})

    # --- "%20 indirim/zam" final price ------------------------------------
    disc = _DISCOUNT_RE.search(normalized)
    if disc:
        kind = disc.group("kind").lower()
        subtract = kind in ("indirim", "iskonto", "azalış", "azalis",
                            "indirimli", "discount", "decrease")
        pct_raw = disc.group("pct1") or disc.group("pct2")
        pct_group = "pct1" if disc.group("pct1") else "pct2"
        pct_start, pct_end = disc.span(pct_group)
        try:
            pct = _parse_number(pct_raw)
        except ValueError:
            return None
        # Price is the nearest number that is not the percent itself.
        price = None
        best_dist = None
        for num_match in _LIST_NUM_RE.finditer(normalized):
            if num_match.start() < pct_end and num_match.end() > pct_start:
                continue
            dist = min(abs(num_match.start() - disc.start()),
                       abs(num_match.end() - disc.end()))
            if best_dist is None or dist < best_dist:
                best_dist = dist
                price = _parse_number(num_match.group(0))
        if price is None or pct < 0:
            return None
        factor = 1 - pct / 100 if subtract else 1 + pct / 100
        value = price * factor
        label = ("indirimli fiyat" if subtract else "zamlı fiyat")
        if english:
            label = "discounted price" if subtract else "increased price"
        claim = _claim_expected(normalized)
        if claim is not None:
            correct = math.isclose(value, claim, rel_tol=1e-9, abs_tol=1e-9)
            return _bool_result(
                correct, f"{_decimal(value)} {'=' if correct else '≠'} {_decimal(claim)}",
                english, {"price": price, "percent": pct, "result": value})
        return _text_result(
            normalized, _decimal(value),
            f"{_decimal(price)} {label}: {_decimal(value)}", english,
            {"price": price, "percent": pct, "result": value,
             "operation": "discount" if subtract else "increase"})

    # --- clock arithmetic -------------------------------------------------
    times = [(int(m.group(1)), int(m.group(2)))
             for m in _TIME_RE.finditer(normalized)
             if int(m.group(2)) < 60 and int(m.group(1)) <= 29]
    if len(times) == 2 and re.search(
            r"arasında|arası|fark|kaç\s+(?:dakika|saat)|"
            r"between|difference|how\s+many\s+(?:minutes|hours)", normalized):
        (h1, m1), (h2, m2) = times[0], times[1]
        minutes = abs((h2 * 60 + m2) - (h1 * 60 + m1))
        answer = f"{minutes} dk"
        return _text_result(
            normalized, answer,
            f"{times[0][0]:02d}:{times[0][1]:02d} → {times[1][0]:02d}:{times[1][1]:02d} = {minutes} dk",
            english, {"start": times[0], "end": times[1],
                      "minutes": minutes, "operation": "time_diff"})

    if len(times) >= 1:
        delta_match = re.search(
            rf"({_NUM_PATTERN})\s*(dakika|saat|minute|minutes|hour|hours)\s*"
            rf"(sonra|önce|ileri|geri|after|before|later|earlier|add|subtract|"
            rf"ekle|çıkar|cikar)?", normalized)
        direction = re.search(
            r"sonra|ileri|after|later|add|ekle", normalized)
        backward = re.search(
            r"önce|geri|before|earlier|subtract|çıkar|cikar", normalized)
        if delta_match:
            delta = _parse_number(delta_match.group(1))
            unit = delta_match.group(2).lower()
            if "saat" in unit or "hour" in unit:
                delta *= 60
            sign = -1 if backward and not direction else 1
            h, m = times[0]
            total = (h * 60 + m + int(round(delta)) * sign) % (24 * 60)
            value = f"{total // 60:02d}:{total % 60:02d}"
            return _text_result(
                normalized, value,
                f"{times[0][0]:02d}:{times[0][1]:02d} {'-' if sign < 0 else '+'} {delta_match.group(1)} {delta_match.group(2)}",
                english, {"time": times[0], "delta": delta, "sign": sign,
                          "operation": "time_shift"})
    return None
