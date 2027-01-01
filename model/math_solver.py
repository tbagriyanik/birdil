"""Safe deterministic solvers for arithmetic, unit, science, and word questions.

Supported user questions are solved before text is sent to the classifier.
"""

import ast
import math
import operator
import random
import re
from typing import Optional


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
_CHAR_MAP = str.maketrans({
    "ç": "c", "ğ": "g", "ı": "i", "ö": "o", "ş": "s", "ü": "u",
})
_WORD_COUNT_RE = re.compile(
    r"^(?P<word>.+?)\s+(?:kelimesinde|kelimesinin|kelimesindeki)\s*"
    r"(?P<operation>kaç(?:\s+adet)?\s+(?:sesli\s+|ünsüz\s+)?harf|"
    r"kaçıncı\s+harf|harf\s+sayısı|harf\s+say|sesli\s+harf\s+say|"
    r"ünsüz\s+harf\s+say).*$",
    re.IGNORECASE,
)
_POSITION_RE = re.compile(
    r"^(?P<word>.+?)\s+(?P<index>\d+)\s*\.?\s*harf(?:i|ı|u|ü)?\s*$",
    re.IGNORECASE,
)
_UNIT_CONVERSIONS = {
    "m": ("length", 1.0), "metre": ("length", 1.0), "meter": ("length", 1.0),
    "cm": ("length", 0.01), "santimetre": ("length", 0.01), "centimeter": ("length", 0.01),
    "centimeters": ("length", 0.01),
    "mm": ("length", 0.001), "km": ("length", 1000.0), "kilometre": ("length", 1000.0),
    "kilometer": ("length", 1000.0), "inch": ("length", 0.0254), "inches": ("length", 0.0254),
    "foot": ("length", 0.3048), "feet": ("length", 0.3048),
    "mile": ("length", 1609.344), "miles": ("length", 1609.344),
    "g": ("mass", 1.0), "gram": ("mass", 1.0), "kg": ("mass", 1000.0), "kilogram": ("mass", 1000.0),
    "mg": ("mass", 0.001), "milligram": ("mass", 0.001),
    "s": ("time", 1.0), "sn": ("time", 1.0), "saniye": ("time", 1.0), "second": ("time", 1.0),
    "dk": ("time", 60.0), "dakika": ("time", 60.0), "minute": ("time", 60.0),
    "h": ("time", 3600.0), "saat": ("time", 3600.0), "hour": ("time", 3600.0),
    "ml": ("volume", 1.0), "millilitre": ("volume", 1.0), "milliliter": ("volume", 1.0),
    "milliliters": ("volume", 1.0),
    "l": ("volume", 1000.0), "litre": ("volume", 1000.0), "liter": ("volume", 1000.0),
    "liters": ("volume", 1000.0),
}
_FORMULAS = {
    "speed": re.compile(
        r"^(?P<distance>-?\d+(?:\.\d+)?)\s*m\s*/\s*(?P<time>-?\d+(?:\.\d+)?)\s*s$"
    ),
    "density": re.compile(
        r"^(?P<mass>-?\d+(?:\.\d+)?)\s*g\s*/\s*(?P<volume>-?\d+(?:\.\d+)?)\s*ml$"
    ),
}


def _decimal(value: float) -> str:
    return format(value, ".12g")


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
    r"^(?P<left>[a-z0-9_+\-*/().,\s×÷^]+?)\s*(?:=|==|eşittir|equal\s+to|equals?)\s*"
    r"(?P<right>-?(?:\d+(?:\.\d+)?|\.\d+))\s*$",
    re.IGNORECASE,
)
# Pattern: "a op b c" without equals sign, e.g. "2-3 1 mi", "2*3 5 mi"
_MATH_NO_EQ_RE = re.compile(
    r"^(?P<left>[0-9+\-*/().\s×÷^]+?)\s+"
    r"(?P<right>-?(?:\d+(?:\.\d+)?|\.\d+))\s*$",
    re.IGNORECASE,
)
_MATH_RESULT_SUFFIX_RE = re.compile(
    r"^(?P<expression>[a-z0-9_+\-*/().,\s×÷^]+?)\s*"
    r"(?:kaç(?:\s+(?:eder|olur|olabilir))?|what\s+is|how\s+much)\s*$",
    re.IGNORECASE,
)
_MATH_FUNCTION_RE = re.compile(r"^[a-z_][a-z0-9_]*\s*\(.*\)$", re.IGNORECASE)
_INCOMPLETE_RE = re.compile(r"^\s*(?P<expression>[0-9+\-*/().,\s]+)(?P<operator>[+\-*/])\s*$")
_CONTINUATION_RE = re.compile(r"^\s*(?P<operator>[+\-*/])\s*(?P<number>-?\d+(?:[.,]\d+)?)\s*(?:kaç.*)?$", re.IGNORECASE)


def expand_math_continuation(text: str, pending: str = "", last_result: str = ""):
    """Expand calculator-style continuation input.

    Examples: ``56+`` -> pending, then ``+6`` -> ``56+6``; after that,
    ``+9`` uses the previous result automatically.
    """
    value = str(text).strip().rstrip("?!.")
    incomplete = _INCOMPLETE_RE.fullmatch(value)
    if incomplete:
        return incomplete.group("expression").strip() + incomplete.group("operator"), True

    continuation = _CONTINUATION_RE.fullmatch(value)
    if continuation:
        base = pending or last_result
        if base:
            number = continuation.group("number").replace(",", ".")
            return f"{base}{continuation.group('operator')}{number}", False
    return value, False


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


def _parse_number(value: str) -> float:
    return float(value.replace(",", "."))


def _invalid_math_result() -> dict:
    return {
        "label_id": 2,
        "label": "bilmiyorum/unsure",
        "display_label": "Bilmiyorum",
        "confidence": 1.0,
        "below_threshold": False,
        "raw_label_id": 2,
        "forced_prediction": False,
        "probs": [{"id": i, "name": n, "prob": 1.0 if i == 2 else 0.0}
                  for i, n in enumerate(("evet/yes", "hayır/no", "bilmiyorum/unsure"))],
        "reason": "Geçersiz veya çözülemeyen matematik işlemi",
        "answer": "Hesaplanamadı",
        "answer_is_result": True,
        "answer_type": "number",
        "text_result": False,
        "details": {},
        "yes_no_answer": "Bilmiyorum",
        "math": True,
        "math_result": True,
        "is_question": True,
        "tokens_per_sec": 0.0,
    }


def _result_text(label_id: int, english: bool) -> str:
    if label_id == 0:
        return "Yes" if english else "Evet"
    return "No" if english else "Hayır"


def _result_labels(label_id: int, english: bool) -> tuple:
    if english:
        return ("evet/yes", "hayır/no", "bilmiyorum/unsure")[label_id], (
            "Yes", "No", "Unsure"
        )[label_id]
    return ("evet/yes", "hayır/no", "bilmiyorum/unsure")[label_id], (
        "Evet", "Hayır", "Bilmiyorum"
    )[label_id]


def _text_result(text: str, answer: str, calculation: str, english: bool,
                 details: Optional[dict] = None) -> dict:
    text_value = bool(details and "word" in details)
    label_id = 0 if text_value else 2
    label, display_label = _result_labels(label_id, english)
    return {
        "label_id": label_id,
        "label": label,
        "display_label": display_label,
        "confidence": 1.0,
        "below_threshold": False,
        "raw_label_id": label_id,
        "forced_prediction": False,
        "probs": [
            {"id": 0, "name": "evet/yes", "prob": 1.0 if label_id == 0 else 0.0},
            {"id": 1, "name": "hayır/no", "prob": 0.0},
            {"id": 2, "name": "bilmiyorum/unsure", "prob": 1.0 if label_id == 2 else 0.0},
        ],
        "reason": calculation,
        "answer": answer,
        "answer_is_result": True,
        "answer_type": "text" if text_value else "number",
        "text_result": text_value,
        "details": details or {},
        "math": True,
        "math_result": not text_value,
        "is_question": True,
        "yes_no_answer": None,
        "tokens_per_sec": 0.0,
    }


def _solve_word_question(normalized: str, english: bool) -> Optional[dict]:
    is_english = english or bool(re.search(r"\b(letter|letters|word)\b", normalized))
    if is_english:
        match = re.match(r"^(?P<word>.+?)\s+(?P<index>\d+)(?:st|nd|rd|th)\s+letter$", normalized)
        if match:
            word = match.group("word").strip(" \t'\"“”‘’. ,?!")
            letters = [char for char in word if char.isalpha()]
            index = int(match.group("index"))
            if 1 <= index <= len(letters):
                return _text_result(normalized, letters[index - 1], f"letter {index}", english,
                                    {"word": word, "letter_count": len(letters),
                                     "requested_index": index,
                                     "counted_letters": letters})
            return _text_result(normalized, "Not found", "Position is outside the word",
                                english, {"word": word, "letter_count": len(letters),
                                          "requested_index": index,
                                          "counted_letters": letters})
    if is_english or normalized.lower().startswith("how many "):
        match = re.match(
            r"^(?P<word>.+?)\s+(?:how\s+many\s+letters|letter\s+count).*$",
            normalized,
        )
        if match:
            word = match.group("word").strip(" \t'\"“”‘’. ,?!")
            count = sum(char.isalpha() for char in word)
            return _text_result(normalized, str(count), f"{count} letters", english,
                                {"word": word, "letter_count": count})
        match = re.match(
            r"^how\s+many\s+(?:letters|vowels|consonants)\s+are\s+in\s+(.+?)\s*\??$",
            normalized,
        )
        if match:
            word = match.group(1).strip(" \t'\"“”‘’. ,?!")
            letters = [char for char in word if char.isalpha()]
            kind = re.search(r"how\s+many\s+(\w+)", normalized).group(1)
            vowels = set("aeiou")
            if kind == "vowels":
                count = sum(char.lower() in vowels for char in letters)
            elif kind == "consonants":
                count = sum(char.isalpha() and char.lower() not in vowels
                            for char in letters)
            else:
                count = len(letters)
            return _text_result(normalized, str(count), f"{count} {kind}", english,
                                {"word": word, "letter_count": len(letters),
                                 "count": count, "kind": kind})
        match = re.match(r"^(?P<word>.+?)\s+(?P<index>\d+)(?:st|nd|rd|th)\s+letter$", normalized)
        if match:
            word = match.group("word").strip(" \t'\"“”‘’. ,?!")
            letters = [char for char in word if char.isalpha()]
            index = int(match.group("index"))
            if 1 <= index <= len(letters):
                return _text_result(normalized, letters[index - 1],
                                    f"letter {index}", english,
                                    {"word": word, "letter_count": len(letters),
                                     "requested_index": index,
                                     "counted_letters": letters})
            return _text_result(normalized, "Not found",
                                "Position is outside the word", english,
                                {"word": word, "letter_count": len(letters),
                                 "requested_index": index})
        match = re.match(
            r"^(?P<index>\d+)(?:st|nd|rd|th)\s+letter\s+of\s+the\s+word\s+(?P<word>.+)$",
            normalized,
        )
        if match:
            word = match.group("word").strip(" \t'\"“”‘’. ,?!")
            letters = [char for char in word if char.isalpha()]
            index = int(match.group("index"))
            if 1 <= index <= len(letters):
                return _text_result(normalized, letters[index - 1],
                                    f"letter {index}", english,
                                    {"word": word, "letter_count": len(letters),
                                     "requested_index": index})
            return _text_result(normalized, "Not found",
                                "Position is outside the word", english,
                                {"word": word, "letter_count": len(letters),
                                 "requested_index": index})
    match = _WORD_COUNT_RE.match(normalized)
    if match:
        word = match.group("word").strip(" \t'\"“”‘’. ,?!")
        ascii_text = word.translate(_CHAR_MAP)
        letters = [char for char in ascii_text if char.isalpha()]
        operation = match.group("operation")
        vowels = set("aeiou")
        if "sesli" in operation or "vowel" in operation:
            count = sum(char.lower() in vowels for char in letters)
            kind = "sesli harf" if not english else "vowel"
        elif "ünsüz" in operation or "consonant" in operation:
            count = sum(char.isalpha() and char.lower() not in vowels
                        for char in letters)
            kind = "ünsüz harf" if not english else "consonant"
        else:
            count = len(letters)
            kind = "harf" if not english else "letters"
        return _text_result(
            normalized, str(count),
            f"{len(letters)} {kind}" if count == len(letters) else f"{count} {kind}",
            english, {"word": word, "letter_count": len(letters),
                      "counted_letters": letters, "count": count, "kind": kind},
        )

    match = _POSITION_RE.match(normalized)
    if match:
        word = match.group("word").strip(" \t'\"“”‘’. ,?!")
        letters = [char for char in word if char.isalpha()]
        index = int(match.group("index"))
        if 1 <= index <= len(letters):
            return _text_result(
                normalized, letters[index - 1],
                f"{index}. harf" if not english else f"letter {index}",
                english, {"word": word, "letter_count": len(letters),
                          "requested_index": index, "counted_letters": letters},
            )
        return _text_result(
            normalized, "Bulunamadı" if not english else "Not found",
            "Harf sırası kelime uzunluğunun dışında" if not english
            else "Position is outside the word",
            english, {"word": word, "letter_count": len(letters), "requested_index": index},
        )
    return None


def _solve_unit_conversion(normalized: str, english: bool) -> Optional[dict]:
    english_units = {
        "meters": "meter", "meter": "meter", "kilometers": "kilometer",
        "kilometer": "kilometre",         "centimeters": "centimeter",
        "centimeter": "centimeter", "millimeters": "millimeter", "millimeter": "millimeter",
        "grams": "gram", "kilograms": "kilogram", "kilogram": "kilogram",
        "milligrams": "milligram", "milligram": "milligram",
        "seconds": "second", "second": "second", "minutes": "minute",
        "minute": "minute", "hours": "hour", "hour": "hour",
        "liters": "liter",         "liter": "liter", "milliliters": "milliliter",
        "milliliter": "milliliter", "inches": "inch", "inch": "inch",
        "feet": "foot", "foot": "foot", "miles": "mile", "mile": "mile",
    }
    english_match = re.fullmatch(
        r"\s*(-?\d+(?:[.,]\d+)?)\s*([a-zçğıöşü]+)\s+"
        r"(?:to|in)\s+([a-zçğıöşü]+)\s*",
        normalized,
    )
    if english_match:
        amount, source, target = english_match.groups()
        source = english_units.get(source, source)
        target = english_units.get(target, target)
        source = {"meter": "metre", "kilometer": "kilometre"}.get(source, source)
        target = {"meter": "metre", "kilometer": "kilometre"}.get(target, target)
        normalized = " ".join((amount, source, target))
    match = re.fullmatch(
        r"\s*(?P<value>-?\d+(?:[.,]\d+)?)\s*(?P<source>[a-zçğıöşü]+)\s+"
        r"(?:kaç\s+)?(?P<target>[a-zçğıöşü]+)(?:\s+(?:eder|olur|yapar))?\s*",
        normalized,
    )
    if not match:
        return None
    value = _parse_number(match.group("value"))
    source = match.group("source")
    target = match.group("target")
    source_unit = _UNIT_CONVERSIONS.get(source)
    target_unit = _UNIT_CONVERSIONS.get(target)
    if not source_unit or not target_unit or source_unit[0] != target_unit[0]:
        return None
    converted = value * source_unit[1] / target_unit[1]
    if english:
        target = {
            "metre": "meter", "kilometre": "kilometer", "gram": "gram",
            "kilogram": "kilogram", "second": "second", "minute": "minute",
            "hour": "hour", "litre": "liter", "millilitre": "milliliter",
            "cm": "centimeter", "mm": "millimeter",
        }.get(target, target)
        source = {
            "metre": "meter", "kilometre": "kilometer", "litre": "liter",
            "millilitre": "milliliter", "cm": "centimeter", "mm": "millimeter",
        }.get(source, source)
    return _text_result(
        normalized, _decimal(converted),
        f"{_decimal(value)} {source} = {_decimal(converted)} {target}",
        english, {"source_value": value, "source_unit": source,
                  "converted_value": converted, "target_unit": target,
                  "formula": "converted = value × source factor / target factor"},
    )


def _solve_science_formula(normalized: str, english: bool) -> Optional[dict]:
    formula_text = normalized
    if english:
        formula_text = re.sub(r"\bmeters?\b", "m", formula_text)
        formula_text = re.sub(r"\bseconds?\b", "s", formula_text)
        formula_text = re.sub(r"\bgrams?\b", "g", formula_text)
        formula_text = re.sub(r"\bmillilit(?:er|re)s?\b", "ml", formula_text)
    formula_input = normalized
    speed_match = re.fullmatch(
        r"\s*(?P<distance>-?\d+(?:\.\d+)?)\s*(?:m|meters?)\s*/\s*"
        r"(?P<time>-?\d+(?:\.\d+)?)\s*(?:s|seconds?)\s*",
        formula_text,
    )
    if speed_match:
        formula_input = (
            f"{speed_match.group('distance')} m / {speed_match.group('time')} s"
        )
    density_match = re.fullmatch(
        r"\s*(?P<mass>-?\d+(?:\.\d+)?)\s*g\s*/\s*"
        r"(?P<volume>-?\d+(?:\.\d+)?)\s*ml\s*",
        formula_text,
    )
    if density_match:
        formula_input = f"{density_match.group('mass')} g / {density_match.group('volume')} ml"
    for name, pattern in _FORMULAS.items():
        match = pattern.fullmatch(formula_input)
        if not match:
            continue
        values = {key: float(value) for key, value in match.groupdict().items()}
        if name == "speed":
            if values["time"] <= 0:
                return _invalid_math_result()
            result = values["distance"] / values["time"]
            answer = f"{result:g} m/s"
            explanation = f"v = d / t = {values['distance']:g} / {values['time']:g} = {result:g} m/s"
        else:
            if values["volume"] <= 0:
                return _invalid_math_result()
            result = values["mass"] / values["volume"]
            answer = f"{result:g} g/ml"
            explanation = f"ρ = m / V = {values['mass']:g} / {values['volume']:g} = {result:g} g/ml"
        return _text_result(
            normalized, answer, explanation, english,
            {"formula": "v = d / t" if name == "speed" else "ρ = m / V",
             "value": result},
        )
    return None


def solve_math_text(text: str) -> Optional[dict]:
    """Return a deterministic result for a supported arithmetic question.

    Returns None when the text is not a supported arithmetic question.
    """
    raw = str(text).strip().rstrip("?!.")
    normalized = (raw.lower().replace("×", "*").replace("÷", "/")
                  .replace("^", "**"))
    english = bool(re.search(
        r"\b(what\s+is|how\s+much|how\s+many|is|equals?|in|to)\b",
        normalized,
    ))
    normalized = normalized.replace("π", "pi")
    normalized = re.sub(
        r"\b(sin|cos|tan|asin|acos|atan|sqrt|abs|floor|ceil|round|log10|log|exp|random|pi|e)\b",
        lambda match: match.group(0).upper(),
        normalized,
    )
    word_result = _solve_word_question(normalized, english)
    if word_result is not None:
        return word_result
    conversion_result = _solve_unit_conversion(normalized, english)
    if conversion_result is not None:
        return conversion_result
    formula_result = _solve_science_formula(normalized, english)
    if formula_result is not None:
        return formula_result
    normalized = re.sub(
        r"\b(sin|cos|tan|asin|acos|atan|sqrt|abs|floor|ceil|round|log10|log|exp|random|pi|e)\b",
        lambda match: match.group(0).upper(),
        normalized,
    )
    result_match = _MATH_RESULT_SUFFIX_RE.match(normalized)
    # A bare expression is also a calculation request: ``2027-1975`` or
    # ``2027-1975?``. Require an operator so ordinary numeric questions are
    # not swallowed by the calculator.
    if not result_match and re.fullmatch(r"\s*[0-9+\-*/().,\s×÷^]+\s*", normalized):
        if re.search(r"[+\-*/×÷^]", normalized):
            result_match = re.match(r"^(?P<expression>.+)$", normalized)
    if not result_match and re.fullmatch(
        r"[a-z0-9_+\-*/().,\s×÷^]+?\s*(?:=|==|equals?\s+-?(?:\d+(?:\.\d+)?|\.\d+))",
        normalized,
    ):
        result_match = re.match(r"^(?P<expression>.+)$", normalized)
    if not result_match and _MATH_FUNCTION_RE.fullmatch(normalized):
        result_match = re.match(r"^(?P<expression>.+)$", normalized)
    if result_match:
        expression = result_match.group("expression").strip()
        try:
            calculated = _safe_eval(ast.parse(expression, mode="eval").body)
            comparison_match = re.fullmatch(
                r"\s*(?:equals?\s+|=)\s*(-?(?:\d+(?:\.\d+)?|\.\d+))\s*",
                normalized[len(expression):],
            )
            if comparison_match:
                expected = _parse_number(comparison_match.group(1))
                correct = math.isclose(calculated, expected, rel_tol=1e-9, abs_tol=1e-9)
                label_id = 0 if correct else 1
                reason = f"{calculated:g} {'=' if correct else '≠'} {expected:g}"
                math_result = False
                answer = _result_text(label_id, english)
                yes_no_answer = answer
                display_label = ("Evet", "Hayır") if not english else ("Yes", "No")
            else:
                label_id = 0
                reason = f"{calculated:g}"
                math_result = True
                answer = f"{calculated:g}"
                yes_no_answer = None
                display_label = ("Evet", "Hayır") if not english else ("Yes", "No")
            return {
                "label_id": label_id,
                "label": ("evet/yes", "hayır/no")[label_id],
                "display_label": display_label[label_id],
                "confidence": 1.0,
                "below_threshold": False,
                "raw_label_id": label_id,
                "forced_prediction": False,
                "probs": [{"id": i, "name": n, "prob": 1.0 if i == label_id else 0.0}
                          for i, n in enumerate(("evet/yes", "hayır/no", "bilmiyorum/unsure"))],
                "reason": reason,
                "answer": answer,
                "answer_is_result": math_result,
                "answer_type": "number",
                "text_result": False,
                "details": {},
                "yes_no_answer": yes_no_answer,
                "math": True,
                "math_result": math_result,
                "expression": expression,
                "tokens_per_sec": 0.0,
                "is_question": True,
            }
        except (SyntaxError, ValueError, TypeError, ZeroDivisionError, OverflowError):
            if not _MATH_FUNCTION_RE.search(expression):
                return None
            return _invalid_math_result()

    word_result = _solve_word_question(normalized, english)
    if word_result is not None:
        return word_result
    conversion_result = _solve_unit_conversion(normalized, english)
    if conversion_result is not None:
        return conversion_result
    formula_result = _solve_science_formula(normalized, english)
    if formula_result is not None:
        return formula_result
    normalized = re.sub(
        r"\b(is|mi|mı|mu|mü|midir|mıdır|mudur|müdür|m|mid|mıd|mud|müd)\b",
        " ", normalized,
    )
    normalized = re.sub(r"\s+", " ", normalized).strip()
    match = _EQUALITY_RE.match(normalized)
    if not match and _MATH_FUNCTION_RE.search(normalized):
        match = re.match(
            r"^(?P<left>.+?)\s*(?:=|==)\s*(?P<right>-?(?:\d+(?:\.\d+)?|\.\d+))$",
            normalized,
        )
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
        answer = _result_text(label_id, english)
        return {
            "label_id": label_id,
            "label": "evet/yes" if correct else "hayır/no",
            "display_label": ("Evet" if correct else "Hayır") if not english else (
                "Yes" if correct else "No"
            ),
            "confidence": 1.0,
            "below_threshold": False,
            "raw_label_id": label_id,
            "forced_prediction": False,
            "probs": [{"id": i, "name": n, "prob": probs[i]}
                      for i, n in enumerate(("evet/yes", "hayır/no", "bilmiyorum/unsure"))],
            "reason": f"{calculated:g} = {expected:g}" if correct else f"{calculated:g} ≠ {expected:g}",
            "answer": answer,
            "answer_is_result": False,
            "answer_type": "text",
            "text_result": False,
            "details": {},
            "yes_no_answer": answer,
            "math": True,
            "math_result": False,
            "expression": left_text,
            "tokens_per_sec": 0.0,
            "is_question": True,
        }
    except (SyntaxError, ValueError, TypeError, ZeroDivisionError, OverflowError):
        return _invalid_math_result()
