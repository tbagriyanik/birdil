"""Safe deterministic solvers for arithmetic, unit, science, and word questions.

Supported user questions are solved before text is sent to the classifier.
"""

import ast
import math
import operator
import random
import re
from fractions import Fraction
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
    "cl": ("volume", 10.0), "centilitre": ("volume", 10.0), "centiliter": ("volume", 10.0),
    "dl": ("volume", 100.0), "desilitre": ("volume", 100.0), "decilitre": ("volume", 100.0),
    "deciliter": ("volume", 100.0),
    # area (base unit: m²)
    "m2": ("area", 1.0), "metrekare": ("area", 1.0), "metersquared": ("area", 1.0),
    "cm2": ("area", 1e-4), "santimetrekare": ("area", 1e-4),
    "mm2": ("area", 1e-6), "milimetrekare": ("area", 1e-6),
    "km2": ("area", 1e6), "kilometrekare": ("area", 1e6),
    "hektar": ("area", 1e4), "hectare": ("area", 1e4), "hectares": ("area", 1e4),
    "ar": ("area", 100.0), "dönüm": ("area", 1000.0), "donum": ("area", 1000.0),
    # speed (base unit: m/s)
    "m/s": ("speed", 1.0), "m/sn": ("speed", 1.0),
    "km/h": ("speed", 1000.0 / 3600.0), "km/saat": ("speed", 1000.0 / 3600.0),
    "km/sn": ("speed", 1000.0), "mil/saat": ("speed", 0.44704),
    # extra mass (base unit: g)
    "ton": ("mass", 1e6), "tonne": ("mass", 1e6), "tonnes": ("mass", 1e6),
    "ons": ("mass", 28.349523125), "ounce": ("mass", 28.349523125),
    "ounces": ("mass", 28.349523125),
    "lb": ("mass", 453.59237), "pound": ("mass", 453.59237), "pounds": ("mass", 453.59237),
    # extra time (base unit: s)
    "gün": ("time", 86400.0), "gun": ("time", 86400.0),
    "day": ("time", 86400.0), "days": ("time", 86400.0),
    "hafta": ("time", 604800.0), "week": ("time", 604800.0), "weeks": ("time", 604800.0),
    # extra length
    "yard": ("length", 0.9144), "yards": ("length", 0.9144), "yarda": ("length", 0.9144),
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
        "tons": "ton", "tonne": "tonne", "pounds": "pound",
        "ounces": "ounce", "yards": "yard", "days": "day", "weeks": "week",
        "hectares": "hectare",
    }
    unit_token = r"[a-zçğıöşü]+(?:/[a-zçğıöşü]+)?"
    english_match = re.fullmatch(
        rf"\s*(-?\d+(?:[.,]\d+)?)\s*({unit_token})\s+"
        rf"(?:to|in)\s+({unit_token})\s*",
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
        rf"\s*(?P<value>-?\d+(?:[.,]\d+)?)\s*(?P<source>{unit_token})\s+"
        rf"(?:kaç\s+)?(?P<target>{unit_token})(?:\s+(?:eder|olur|yapar))?\s*",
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


# ---------------------------------------------------------------------------
# Extended deterministic solvers: fractions, equations, percent/interest,
# geometry, physics and temperature. Everything stays numeric/deterministic.
# ---------------------------------------------------------------------------

_NUM_PATTERN = r"-?\d+(?:[.,]\d+)?"
_NUM_TOKEN = r"-?\d+(?:[.,]\d+)?"
_NUM_TOKEN_RE = re.compile(r"(?<![\w/.,])-?\d+(?:[.,]\d+)?(?![\w])")
_FRACTION_SAFE_CHARS = re.compile(r"[0-9+\-*/().\s]+")
_MIXED_NUMBER_RE = re.compile(r"(?<![\d./])(\d+)\s+(\d+)\s*/\s*(\d+)(?![\d/])")
_CLAIM_PARTICLES_RE = re.compile(
    r"\s*(?:midir|mid|mı|mi|mu|mü|dır|dir|tir|tür|doğru|dogru|correct)\b"
)


def _is_claim_number(text: str, match: re.Match) -> bool:
    """True when the number looks like a claimed answer (``= 12`` / ``12 midir``)."""
    before = text[max(0, match.start() - 3):match.start()]
    if "=" in before:
        return True
    return bool(_CLAIM_PARTICLES_RE.match(text[match.end():match.end() + 14]))


def _claimed_value(normalized: str) -> Optional[float]:
    match = re.search(rf"(?:=|==|equals?)\s*({_NUM_PATTERN})\s*$", normalized)
    if not match:
        match = re.search(
            rf"({_NUM_PATTERN})\s*(?:midir|mid|mı|mi|mu|mü|dır|dir|tir|tür|doğru|dogru|correct)\s*\??$",
            normalized,
        )
    if not match:
        match = re.search(rf"\bis it\s*({_NUM_PATTERN})\s*\??$", normalized)
    if not match:
        return None
    return _parse_number(match.group(1))


def _claim_result(normalized: str, calculated: float, english: bool,
                  expression: str = "") -> Optional[dict]:
    expected = _claimed_value(normalized)
    if expected is None:
        return None
    correct = math.isclose(calculated, expected, rel_tol=1e-6, abs_tol=1e-6)
    label_id = 0 if correct else 1
    answer = _result_text(label_id, english)
    probs = [0.0, 0.0, 0.0]
    probs[label_id] = 1.0
    return {
        "label_id": label_id,
        "label": ("evet/yes", "hayır/no")[label_id],
        "display_label": ("Evet" if correct else "Hayır") if not english else (
            "Yes" if correct else "No"
        ),
        "confidence": 1.0,
        "below_threshold": False,
        "raw_label_id": label_id,
        "forced_prediction": False,
        "probs": [{"id": i, "name": n, "prob": probs[i]}
                  for i, n in enumerate(("evet/yes", "hayır/no", "bilmiyorum/unsure"))],
        "reason": f"{calculated:g} {'=' if correct else '≠'} {expected:g}",
        "answer": answer,
        "answer_is_result": False,
        "answer_type": "text",
        "text_result": False,
        "details": {},
        "yes_no_answer": answer,
        "math": True,
        "math_result": False,
        "expression": expression or normalized,
        "tokens_per_sec": 0.0,
        "is_question": True,
    }


# --- fractions -------------------------------------------------------------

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


# --- equations -------------------------------------------------------------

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


# --- percent / interest ----------------------------------------------------

def _solve_percent(normalized: str, english: bool) -> Optional[dict]:
    if re.search(r"faiz|interest", normalized):
        return None
    num = _NUM_PATTERN
    base = pct = value = None
    percent_value = False
    reason_override = None
    detail = {}

    match = re.match(rf"what\s+is\s+({num})\s*(?:%|percent)\s+of\s+({num})", normalized)
    if match:
        pct_n, base_n = (_parse_number(match.group(1)), _parse_number(match.group(2)))
        base, pct, value = base_n, pct_n, base_n * pct_n / 100
        reason_override = f"{pct_n:g}% of {base_n:g} = {value:g}"
    if value is None:
        match = re.match(rf"({num})\s*(?:%|percent)\s+of\s+({num})\b", normalized)
        if match:
            pct_n, base_n = (_parse_number(match.group(1)), _parse_number(match.group(2)))
            base, pct, value = base_n, pct_n, base_n * pct_n / 100
            reason_override = f"{pct_n:g}% of {base_n:g} = {value:g}"
    if value is None:
        match = re.match(rf"what\s+percent\s+of\s+({num})\s+is\s+({num})", normalized) or \
            re.match(rf"({num})\s+is\s+what\s+percent\s+of\s+({num})", normalized)
        if match:
            groups = match.groups()
            part, whole = (_parse_number(groups[1]), _parse_number(groups[0])) \
                if "what percent of" in normalized else (_parse_number(groups[0]), _parse_number(groups[1]))
            if whole:
                base, value = whole, part / whole * 100
                percent_value = True
    if value is None:
        match = re.match(
            rf"(?:increase|decrease)\s+({num})\s+by\s+({num})\s*(?:%|percent)", normalized)
        if match:
            base, pct = _parse_number(match.group(1)), _parse_number(match.group(2))
            factor = 1 + pct / 100 if normalized.startswith("increase") else 1 - pct / 100
            value = base * factor
    if value is None:
        match = re.match(
            rf"^({num})\s*['’]?\s*(?:nin|nın|nun|nün|in|ın|un|ün|den|dan|ten|tan)?\s*"
            rf"(?:yüzde|%)\s*({num})\s*['’]?\s*(?:si|sı|i|ı|u|ü)?\s*(?P<tail>.*)$",
            normalized,
        )
        if match:
            base, pct = _parse_number(match.group(1)), _parse_number(match.group(2))
            tail = match.group("tail")
            if re.search(r"artır|artir|yükselt|zam|fazla", tail):
                value = base * (1 + pct / 100)
            elif re.search(r"azalt|eksilt|düşür|indirim|eksi", tail):
                value = base * (1 - pct / 100)
            else:
                value = base * pct / 100
    if value is None:
        match = re.match(
            rf"^(?:%|yüzde)\s*({num})\s*['’]?\s*(?:si|sı|i|ı|u|ü)?\s*({num})\s*"
            rf"(?:olan|edecek|eder|olur|karşılık\s+gelen)?\s*(?:sayı|tutar|değer)?.*$",
            normalized,
        )
        if match:
            pct, found = _parse_number(match.group(1)), _parse_number(match.group(2))
            if pct:
                base, value = found * 100 / pct, found * 100 / pct
                reason_override = f"%{_decimal(pct)} karşılığı {_decimal(found)} → sayı = {_decimal(value)}"
    if value is None:
        match = re.match(
            rf"^({num})\s*,?\s*({num})\s*['’]?\s*"
            rf"(?:nin|nın|nun|nün|in|ın|un|ün)?\s*yüzde\s*kaçı?.*$",
            normalized,
        )
        if match:
            part, whole = _parse_number(match.group(1)), _parse_number(match.group(2))
            if whole:
                base, value = whole, part / whole * 100
                percent_value = True
    if value is None:
        return None
    detail = {"base": base, "percent": pct, "value": value}
    if percent_value:
        answer = f"{_decimal(value)}%"
        reason = f"{_decimal(value)}%"
    else:
        answer = _decimal(value)
        reason = reason_override or (
            f"%{_decimal(pct)} of {_decimal(base)} = {_decimal(value)}" if english
            else f"{_decimal(base)}'nin %{_decimal(pct)}'si = {_decimal(value)}"
        )
    claim = _claim_result(normalized, value, english)
    if claim is not None:
        return claim
    return _text_result(normalized, answer, reason, english, detail)


def _solve_interest(normalized: str, english: bool) -> Optional[dict]:
    if not re.search(r"faiz|interest", normalized):
        return None
    num = _NUM_PATTERN
    rate_match = re.search(rf"(?:yüzde|percent|%)\s*['’]?\s*({num})", normalized)
    if rate_match is None:
        rate_match = re.search(rf"({num})\s*(?:yüzde|percent|%)", normalized)
    if rate_match is None:
        return None
    rate = _parse_number(rate_match.group(1))

    year_match = re.search(rf"({num})\s*(?:yıllık|yıl|sene|yıllar|years?|yrs?)\b", normalized)
    if year_match is None:
        month_match = re.search(rf"({num})\s*ay\b", normalized)
        if month_match is None:
            return None
        years = _parse_number(month_match.group(1)) / 12
    else:
        years = _parse_number(year_match.group(1))

    principal = None
    currency = re.search(
        rf"({num})\s*(?:tl|₺|lira|dolar|euro|usd|eur|para|anapara|principal)\b", normalized)
    if currency:
        principal = _parse_number(currency.group(1))
    else:
        skip_spans = {rate_match.span(1)}
        if year_match:
            skip_spans.add(year_match.span(1))
        for number in _NUM_TOKEN_RE.finditer(normalized):
            if any(number.start() >= s and number.end() <= e for s, e in skip_spans):
                continue
            principal = _parse_number(number.group(0))
            break
    if principal is None:
        return None

    compound = bool(re.search(r"bileşik|bilesik|compound", normalized))
    if compound:
        total = principal * (1 + rate / 100) ** years
    else:
        total = principal * (1 + rate / 100 * years)
    interest = total - principal
    wants_total = bool(re.search(
        r"toplam|total|birikim|final|son\s+tutar|kaç\s+para|ne\s+kadar\s+para", normalized))
    value = total if wants_total else interest
    label = "toplam" if wants_total else "faiz"
    claim = _claim_result(normalized, value, english)
    if claim is not None:
        return claim
    return _text_result(
        normalized, _decimal(value),
        f"P={_decimal(principal)}, r=%{_decimal(rate)}, t={_decimal(years)} yıl → "
        f"{'bileşik' if compound else 'basit'} {label} = {_decimal(value)}",
        english,
        {"principal": principal, "rate": rate, "years": years,
         "compound": compound, "interest": interest, "total": total,
         "requested": "total" if wants_total else "interest"},
    )


# --- geometry ---------------------------------------------------------------

_GEOM_SHAPES = [
    ("right_triangle", re.compile(r"dik\s+üçgen|dik\s+ucgen|right\s+triangle", re.IGNORECASE)),
    ("rectangle", re.compile(r"dikdörtgen|dikdortgen|rectangle", re.IGNORECASE)),
    ("square", re.compile(r"kare\w*|square", re.IGNORECASE)),
    ("triangle", re.compile(r"üçgen|ucgen|triangle", re.IGNORECASE)),
    ("circle", re.compile(r"daire|çember|cember|circle", re.IGNORECASE)),
    ("cube", re.compile(r"küp\w*|kup\w*|cube", re.IGNORECASE)),
    ("sphere", re.compile(r"küre|kure|sphere", re.IGNORECASE)),
    ("cylinder", re.compile(r"silindir|cylinder", re.IGNORECASE)),
]


def _geom_metric(normalized: str) -> Optional[str]:
    if re.search(r"hipotenüs|hipotenus|hypotenuse", normalized):
        return "hypotenuse"
    if re.search(r"yüzey|surface", normalized):
        return "surface"
    if re.search(r"çevre|perimeter|circumference", normalized):
        return "perimeter"
    if re.search(r"hacm\w*|volume", normalized):
        return "volume"
    if re.search(r"alan|area", normalized):
        return "area"
    return None


def _numbers_near(text: str, match: re.Match, span: int = 45, count: int = 3):
    lo, hi = max(0, match.start() - span), min(len(text), match.end() + span)
    numbers = []
    for number in _NUM_TOKEN_RE.finditer(text, lo, hi):
        if _is_claim_number(text, number):
            continue
        numbers.append(_parse_number(number.group(0)))
        if len(numbers) >= count:
            break
    return numbers


def _solve_geometry(normalized: str, english: bool) -> Optional[dict]:
    metric = _geom_metric(normalized)
    if metric is None:
        return None
    for kind, pattern in _GEOM_SHAPES:
        match = pattern.search(normalized)
        if not match:
            continue
        nums = _numbers_near(normalized, match)
        diameter = bool(re.search(
            r"(?<!yarı)çap\w*|diameter",
            normalized[max(0, match.start() - 20):match.end() + 20], re.IGNORECASE))
        pi = math.pi
        value = None
        formula = ""
        inputs = {}
        if kind == "right_triangle":
            if len(nums) < 2:
                return None
            a, b = nums[0], nums[1]
            inputs = {"leg_a": a, "leg_b": b}
            if metric == "hypotenuse":
                value = math.hypot(a, b)
                formula = f"c = √(a² + b²) = √({a:g}² + {b:g}²)"
            elif metric == "area":
                value = a * b / 2
                formula = f"A = a × h / 2 = {a:g} × {b:g} / 2"
        elif kind == "rectangle":
            if len(nums) < 2:
                return None
            length, width = nums[0], nums[1]
            inputs = {"length": length, "width": width}
            if metric == "area":
                value = length * width
                formula = f"A = a × b = {length:g} × {width:g}"
            elif metric == "perimeter":
                value = 2 * (length + width)
                formula = f"Ç = 2(a + b) = 2({length:g} + {width:g})"
        elif kind == "square":
            if not nums:
                return None
            side = nums[0]
            inputs = {"side": side}
            if metric == "area":
                value = side * side
                formula = f"A = a² = {side:g}²"
            elif metric == "perimeter":
                value = 4 * side
                formula = f"Ç = 4a = 4 × {side:g}"
        elif kind == "triangle":
            if len(nums) < 2:
                return None
            base_n, height = nums[0], nums[1]
            inputs = {"base": base_n, "height": height}
            if metric == "area":
                value = base_n * height / 2
                formula = f"A = taban × yükseklik / 2 = {base_n:g} × {height:g} / 2"
        elif kind == "circle":
            if not nums:
                return None
            radius = nums[0] / 2 if diameter else nums[0]
            inputs = {"radius": radius, "diameter": diameter}
            if metric == "area":
                value = pi * radius * radius
                formula = f"A = πr² = π × {radius:g}²"
            elif metric == "perimeter":
                value = 2 * pi * radius
                formula = f"Ç = 2πr = 2π × {radius:g}"
        elif kind == "cube":
            if not nums:
                return None
            side = nums[0]
            inputs = {"side": side}
            if metric == "volume":
                value = side ** 3
                formula = f"V = a³ = {side:g}³"
            elif metric == "surface":
                value = 6 * side * side
                formula = f"Yüzey = 6a² = 6 × {side:g}²"
        elif kind == "sphere":
            if not nums:
                return None
            radius = nums[0]
            inputs = {"radius": radius}
            if metric == "volume":
                value = 4 * pi * radius ** 3 / 3
                formula = f"V = 4πr³/3 = 4π × {radius:g}³ / 3"
            elif metric == "surface":
                value = 4 * pi * radius * radius
                formula = f"Yüzey = 4πr² = 4π × {radius:g}²"
        elif kind == "cylinder":
            if len(nums) < 2:
                return None
            radius, height = nums[0], nums[1]
            inputs = {"radius": radius, "height": height}
            if metric == "volume":
                value = pi * radius * radius * height
                formula = f"V = πr²h = π × {radius:g}² × {height:g}"
            elif metric == "surface":
                value = 2 * pi * radius * (radius + height)
                formula = f"Yüzey = 2πr(r + h) = 2π × {radius:g} × ({radius:g} + {height:g})"
        if value is None:
            return None
        claim = _claim_result(normalized, value, english)
        if claim is not None:
            return claim
        return _text_result(
            normalized, _decimal(value),
            f"{kind}: {formula} = {_decimal(value)}", english,
            {"shape": kind, "metric": metric, "inputs": inputs, "value": value},
        )
    return None


# --- physics -----------------------------------------------------------------

def _unit_value(text: str, unit_re: str, span: int = 12) -> Optional[float]:
    """Number adjacent to a unit word, e.g. ``12 volt`` or ``voltaj 12``."""
    for match in re.finditer(unit_re, text):
        lo = max(0, match.start() - span)
        numbers = [n for n in _NUM_TOKEN_RE.finditer(text, lo, match.start())
                   if not _is_claim_number(text, n)]
        if numbers:
            return _parse_number(numbers[-1].group(0))
        hi = min(len(text), match.end() + span)
        numbers = [n for n in _NUM_TOKEN_RE.finditer(text, match.end(), hi)
                   if not _is_claim_number(text, n)]
        if numbers:
            return _parse_number(numbers[0].group(0))
    return None


def _phys_result(normalized: str, value: float, unit: str, reason: str,
                 english: bool, details: dict) -> dict:
    claim = _claim_result(normalized, value, english)
    if claim is not None:
        return claim
    return _text_result(normalized, f"{_decimal(value)} {unit}", reason, english, details)


def _solve_physics(normalized: str, english: bool) -> Optional[dict]:
    # Ohm's law: V = I·R
    if re.search(r"ohm|akım|akis|current|voltaj|voltage|direnç|direnc|resistance|\bvolt|amper", normalized):
        voltage = _unit_value(normalized, r"volt\w*|voltage|potansiyel\s+fark")
        current = _unit_value(normalized, r"amper\w*|amp\w*|akım\w*|current")
        resistance = _unit_value(normalized, r"ohm\w*|ω|direnç\w*|direnc\w*|resistance")
        values = {"V": voltage, "I": current, "R": resistance}
        asks_current = bool(re.search(r"akım|current|amper", normalized))
        asks_resistance = bool(re.search(r"direnç|direnc|resistance|ohm", normalized))
        asks_voltage = bool(re.search(r"voltaj|voltage|\bvolt", normalized))
        if asks_current and voltage is not None and resistance is not None:
            result = voltage / resistance
            return _phys_result(normalized, result, "A",
                                f"I = V / R = {_decimal(voltage)} / {_decimal(resistance)} = {_decimal(result)} A",
                                english, {**values, "formula": "I = V / R"})
        if asks_resistance and voltage is not None and current is not None:
            result = voltage / current
            return _phys_result(normalized, result, "Ω",
                                f"R = V / I = {_decimal(voltage)} / {_decimal(current)} = {_decimal(result)} Ω",
                                english, {**values, "formula": "R = V / I"})
        if asks_voltage and current is not None and resistance is not None:
            result = current * resistance
            return _phys_result(normalized, result, "V",
                                f"V = I × R = {_decimal(current)} × {_decimal(resistance)} = {_decimal(result)} V",
                                english, {**values, "formula": "V = I × R"})
        known = [k for k, v in values.items() if v is not None]
        if len(known) == 2:
            missing = ({"V", "I", "R"} - set(known)).pop()
            if missing == "I":
                result = voltage / resistance
                return _phys_result(normalized, result, "A",
                                    f"I = V / R = {_decimal(voltage)} / {_decimal(resistance)} = {_decimal(result)} A",
                                    english, {**values, "formula": "I = V / R"})
            if missing == "R":
                result = voltage / current
                return _phys_result(normalized, result, "Ω",
                                    f"R = V / I = {_decimal(voltage)} / {_decimal(current)} = {_decimal(result)} Ω",
                                    english, {**values, "formula": "R = V / I"})
            result = current * resistance
            return _phys_result(normalized, result, "V",
                                f"V = I × R = {_decimal(current)} × {_decimal(resistance)} = {_decimal(result)} V",
                                english, {**values, "formula": "V = I × R"})

    mass = _unit_value(normalized, r"kg\b|kilogram\w*|\bmass\b|kütle\w*")
    speed = _unit_value(normalized, r"m/s\b|km/h\b|km/saat\b|hız\b|hiz\b|velocity\b|speed\b")
    accel = _unit_value(normalized, r"m/s²|m/s2|m/s\^2|ivme\b|hızlanma\w*|acceleration\b|accel\b")
    force = _unit_value(normalized, r"newton\w*|\bn\b|force\b|kuvvet\w*")
    distance = _unit_value(normalized, r"metre\b|meter\b|\bm\b|mesafe\w*|distance\w*|yol\b")
    height = _unit_value(normalized, r"metre\b|meter\b|yükseklik\w*|height\b") or distance

    if re.search(r"kinetik|kinetic", normalized) and mass is not None and speed is not None:
        result = 0.5 * mass * speed * speed
        return _phys_result(normalized, result, "J",
                            f"E = mv²/2 = {mass:g} × {speed:g}² / 2 = {_decimal(result)} J",
                            english, {"mass": mass, "speed": speed, "formula": "E_k = mv²/2"})
    if re.search(r"potansiyel\s+enerj|potential\s+enerj|yerçekimi", normalized) \
            and mass is not None and height is not None:
        g = 9.81
        result = mass * g * height
        return _phys_result(normalized, result, "J",
                            f"E = mgh = {mass:g} × 9.81 × {height:g} = {_decimal(result)} J",
                            english, {"mass": mass, "height": height, "g": g, "formula": "E_p = mgh"})
    if re.search(r"\biş\b|\bwork\b|enerji", normalized) \
            and force is not None and distance is not None:
        result = force * distance
        return _phys_result(normalized, result, "J",
                            f"W = F × d = {_decimal(force)} × {_decimal(distance)} = {_decimal(result)} J",
                            english, {"force": force, "distance": distance, "formula": "W = F × d"})
    if re.search(r"kuvvet|force", normalized):
        if mass is not None and accel is not None:
            result = mass * accel
            return _phys_result(normalized, result, "N",
                                f"F = m × a = {mass:g} × {_decimal(accel)} = {_decimal(result)} N",
                                english, {"mass": mass, "acceleration": accel, "formula": "F = ma"})
        if force is not None and accel is not None:
            result = force / accel
            return _phys_result(normalized, result, "kg",
                                f"m = F / a = {_decimal(force)} / {_decimal(accel)} = {_decimal(result)} kg",
                                english, {"force": force, "acceleration": accel, "formula": "m = F / a"})
        if force is not None and mass is not None:
            result = force / mass
            return _phys_result(normalized, result, "m/s²",
                                f"a = F / m = {_decimal(force)} / {mass:g} = {_decimal(result)} m/s²",
                                english, {"force": force, "mass": mass, "formula": "a = F / m"})
    return None


# --- temperature ------------------------------------------------------------

_TEMP_WORDS = {
    "santigrat": "c", "celsius": "c", "centigrade": "c", "celsiusderece": "c",
    "fahrenheit": "f", "kelvin": "k",
}
_TEMP_MENTION_RE = re.compile(
    r"santigrat|celsius|centigrade|fahrenheit|kelvin|°\s*([cfk])\b|\b([cfk])\s*derece",
    re.IGNORECASE,
)


def _temp_unit(word: str) -> Optional[str]:
    lowered = word.lower()
    for key, unit in _TEMP_WORDS.items():
        if key in lowered:
            return unit
    letter = re.search(r"([cfk])", lowered)
    return letter.group(1) if letter else None


def _temp_convert(value: float, source: str, target: str) -> float:
    if source == "c":
        celsius = value
    elif source == "f":
        celsius = (value - 32) * 5 / 9
    else:
        celsius = value - 273.15
    if target == "c":
        return celsius
    if target == "f":
        return celsius * 9 / 5 + 32
    return celsius + 273.15


def _solve_temperature(normalized: str, english: bool) -> Optional[dict]:
    if not re.search(
            r"çevir|donüştür|convert|sıcaklık|temperature|kaç|nedir|değer|midir|doğru|correct|is it",
            normalized):
        return None
    mentions = []
    for match in _TEMP_MENTION_RE.finditer(normalized):
        unit = _temp_unit(match.group(0))
        if unit:
            mentions.append((match.start(), match.end(), unit))
    if len(mentions) < 2:
        return None
    (s_start, s_end, source), (_, _, target) = mentions[0], mentions[1]
    value = _nearest_number(normalized, s_start, s_end, span=25)
    if value is None:
        return None
    try:
        converted = _temp_convert(value, source, target)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None
    claim = _claim_result(normalized, converted, english)
    if claim is not None:
        return claim
    source_label = {"c": "°C", "f": "°F", "k": "K"}[source]
    target_label = {"c": "°C", "f": "°F", "k": "K"}[target]
    return _text_result(
        normalized, f"{_decimal(converted)} {target_label}",
        f"{_decimal(value)} {source_label} = {_decimal(converted)} {target_label}",
        english, {"value": value, "source_unit": source, "target_unit": target,
                  "converted": converted},
    )


def _nearest_number(text: str, start: int, end: int, span: int = 30) -> Optional[float]:
    lo, hi = max(0, start - span), min(len(text), end + span)
    best, best_dist = None, None
    for number in _NUM_TOKEN_RE.finditer(text, lo, hi):
        if _is_claim_number(text, number):
            continue
        distance = 0 if start <= number.start() and number.end() <= end else \
            min(abs(number.start() - end), abs(start - number.end()))
        if best_dist is None or distance < best_dist:
            best, best_dist = _parse_number(number.group(0)), distance
    return best


def _bool_result(correct: bool, reason: str, english: bool,
                 details: Optional[dict] = None) -> dict:
    """Yes/no deterministic result for computed comparisons and analyses."""
    label_id = 0 if correct else 1
    answer = _result_text(label_id, english)
    return {
        "label_id": label_id,
        "label": ("evet/yes", "hayır/no")[label_id],
        "display_label": (("Evet", "Hayır") if not english
                          else ("Yes", "No"))[label_id],
        "confidence": 1.0,
        "below_threshold": False,
        "raw_label_id": label_id,
        "forced_prediction": False,
        "probs": [{"id": i, "name": n, "prob": 1.0 if i == label_id else 0.0}
                  for i, n in enumerate(("evet/yes", "hayır/no", "bilmiyorum/unsure"))],
        "reason": reason,
        "answer": answer,
        "answer_is_result": False,
        "answer_type": "text",
        "text_result": False,
        "details": details or {},
        "yes_no_answer": answer,
        "math": True,
        "math_result": False,
        "tokens_per_sec": 0.0,
        "is_question": True,
    }


_CLAIM_PARTICLE = (
    r"(?:miyim|mıyım|muyum|müyüm|misin|mısın|musun|müsün|miyiz|mıyız|muyuz|müyüz|"
    r"misiniz|mısınız|musunuz|müsünüz|midir|mıdır|mudur|müdür|miydi|mıydı|muydu|müydü|"
    r"mi|mı|mu|mü|değil|doğru\s+mu|yanlış\s+mu)"
)
_CLAIM_END_RE = re.compile(
    rf"({_NUM_TOKEN})\s*{_CLAIM_PARTICLE}\s*$",
    re.IGNORECASE,
)


def _claim_expected(normalized: str) -> Optional[float]:
    """Trailing claimed number in '... 25 midir?' style questions."""
    match = _CLAIM_END_RE.search(normalized)
    if match:
        try:
            return _parse_number(match.group(1))
        except ValueError:
            return None
    return None


# ---------------------------------------------------------------------------
# Text / word analysis beyond the basic letter counters
# ---------------------------------------------------------------------------

_QUOTED_RE = re.compile(r"['\"“”‘’]([^'\"“”‘’]{1,80})['\"“”‘’]")


def _analysis_target(normalized: str, raw: str) -> Optional[str]:
    """Best-effort extraction of the word/phrase a question is about."""
    quoted = _QUOTED_RE.search(raw or normalized)
    if quoted:
        return quoted.group(1).strip()
    return None


def _word_letters(text: str, ascii_only: bool = True) -> str:
    letters = "".join(char for char in text if char.isalpha())
    if ascii_only:
        letters = letters.translate(_CHAR_MAP)
    return letters


def _is_palindrome(letters: str) -> bool:
    folded = letters.casefold()
    return len(folded) > 1 and folded == folded[::-1]


def _solve_text_analysis(normalized: str, english: bool,
                         raw: str = "") -> Optional[dict]:
    """Word-count, first/last letter, letter frequency, reverse, palindrome."""
    target = _analysis_target(normalized, raw)

    # ---- how many words -------------------------------------------------
    if re.search(r"\bkaç\s+kelime\b", normalized) or re.search(
            r"how\s+many\s+words\b", normalized):
        if target:
            source = target
        else:
            match = re.search(
                r"(?:içinde|içerisinde|metninde|cümlesinde|in|of)\s+(.+?)\s*$",
                normalized)
            source = match.group(1) if match else ""
        source = source.strip(" ?.!\"'“”‘’")
        if source:
            count = len(source.split())
            return _text_result(
                normalized, str(count), f"{count} kelime" if not english
                else f"{count} words", english,
                {"text": source, "word_count": count, "kind": "word_count"})

    # ---- first / last letter -------------------------------------------
    pos_match = re.search(r"\b(ilk|son|first|last)\s+harf", normalized)
    en_pos = re.search(r"\b(first|last)\s+letter\b", normalized)
    position = None
    if pos_match:
        position = "first" if pos_match.group(1) in ("ilk", "first") else "last"
    elif en_pos:
        position = "first" if en_pos.group(1) == "first" else "last"
    if position:
        letters = _word_letters(target or "", ascii_only=False)
        if letters:
            letter = letters[0] if position == "first" else letters[-1]
            return _text_result(
                normalized, letter,
                f"{position} letter" if english else f"{position} harf",
                english, {"word": target or "", "letter": letter,
                          "position": position})
        return None

    # ---- specific letter frequency --------------------------------------
    freq_match = re.search(
        r"(?:kelimesinde|kelimesi|kelimesindeki|içinde|in)\s*"
        r"['\"‘’]?\s*([a-zA-ZçğıöşüÇĞİÖŞÜ])\s*['\"’]?\s*"
        r"harf[ıi]?\s+(?:kaç\s+(?:kez|defa|tane)|kaç)\b", normalized)
    en_freq = re.search(
        r"how\s+many\s+(?:times\s+)?(?:does\s+)?['\"]?([a-z])['\"]?\s+"
        r"(?:appear|occur|show up)\s+in\b", normalized)
    freq = freq_match or en_freq
    if freq:
        letter = freq.group(1).lower()
        letters = _word_letters(target or "", ascii_only=False)
        haystack = letters.casefold()
        needle = letter.translate(_CHAR_MAP).casefold()
        count = sum(1 for ch in haystack
                    if ch.translate(_CHAR_MAP).casefold() == needle)
        return _text_result(
            normalized, str(count),
            f"'{letter}' {count} kez" if not english
            else f"'{letter}' {count} times", english,
            {"word": target or "", "letter": letter, "count": count,
             "kind": "letter_frequency"})

    # ---- contains letter -> yes/no --------------------------------------
    contains = re.search(
        r"(?:kelimesinde|kelimesi|kelimesindeki)\s*['\"‘’]?\s*"
        r"([a-zA-ZçğıöşüÇĞİÖŞÜ])\s*['\"’]?\s*harf[ıi]?\s+"
        r"(?:var|yok)\s*m[ıiuü]\b", normalized)
    en_contains = re.search(
        r"\bdoes\b.+?\bcontain\b.+?['\"]?([a-z])['\"]?", normalized)
    if contains or en_contains:
        letter = (contains or en_contains).group(1).lower()
        letters = _word_letters(target or "", ascii_only=False)
        haystack = letters.casefold()
        needle = letter.translate(_CHAR_MAP).casefold()
        found = any(ch.translate(_CHAR_MAP).casefold() == needle
                    for ch in haystack)
        # "harf yok mu" flips the expected polarity.
        if contains and re.search(r"yok\s*m[ıiuü]", contains.group(0)):
            found = not found
        return _bool_result(
            found, f"'{letter}' içeriyor mu" if not english
            else f"contains '{letter}'", english,
            {"word": target or "", "letter": letter, "found": found})

    # ---- reverse --------------------------------------------------------
    if re.search(r"ters(?:i|ine| çevir| çevirir|i çevir)", normalized) or \
            re.search(r"\b(?:reverse|backwards?)\b", normalized):
        letters = _word_letters(target or "", ascii_only=False)
        if letters:
            reversed_text = letters[::-1]
            return _text_result(
                normalized, reversed_text,
                "tersi" if not english else "reversed", english,
                {"word": target or "", "reversed": reversed_text,
                 "kind": "reverse"})

    # ---- palindrome -----------------------------------------------------
    if re.search(r"palindrom\s+m[ıiuü]\b", normalized) or re.search(
            r"\bpalindrome\b", normalized):
        letters = _word_letters(target or "", ascii_only=False)
        if letters:
            ok = _is_palindrome(letters)
            return _bool_result(
                ok, f"palindrom: {letters}" if not english
                else f"palindrome: {letters}", english,
                {"word": target or "", "letters": letters})

    # ---- uppercase letter count (needs raw, normalization lowercases) ---
    if re.search(r"büyük\s+harf", normalized) and raw:
        count = sum(1 for ch in raw if ch.isalpha() and ch.isupper())
        return _text_result(
            normalized, str(count),
            f"{count} büyük harf" if not english
            else f"{count} uppercase letters", english,
            {"text": raw, "count": count, "kind": "uppercase_count"})

    return None


# ---------------------------------------------------------------------------
# Number-list aggregates: average / sum / difference / product / min / max
# ---------------------------------------------------------------------------

_LIST_NUM_RE = re.compile(_NUM_TOKEN)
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


def _op_pattern(keyword: str) -> "re.Pattern":
    # Turkish k->g softening: "büyük" becomes "büyüğü", "küçük" -> "küçüğü".
    stem = keyword[:-1] + "[kğ]" if keyword.endswith("k") else keyword
    return re.compile(rf"\b{stem}(?:{_OP_SUFFIX})*\b", re.I)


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


# ---------------------------------------------------------------------------
# Number properties: powers, roots, factorial, fractions, gcd/lcm
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Ratio / proportion, discount & price change, clock arithmetic
# ---------------------------------------------------------------------------

_PROPORTION_RE = re.compile(
    rf"({_NUM_TOKEN})\s*:\s*({_NUM_TOKEN})\s*=\s*({_NUM_TOKEN}|[a-z?]+)\s*:\s*"
    rf"({_NUM_TOKEN}|[a-z?]+)", re.I)
_RATIO_SPLIT_RE = re.compile(
    rf"({_NUM_TOKEN})[^0-9]{{0,25}}?({_NUM_TOKEN})\s*:\s*({_NUM_TOKEN})\s*"
    rf"oran(?:ında|inda|ına|ina)?", re.I)
_RATIO_SPLIT_RE2 = re.compile(
    rf"({_NUM_TOKEN})\s*:\s*({_NUM_TOKEN})\s*oran(?:ında|inda|ına|ina)?"
    rf"[^0-9]{{0,25}}?({_NUM_TOKEN})", re.I)
_DISCOUNT_RE = re.compile(
    rf"(?:(?P<pct1>{_NUM_TOKEN})\s*%|%\s*(?P<pct2>{_NUM_TOKEN}))\s*"
    rf"(?P<kind>indirim|iskonto|zam|artış|artis|azalış|azalis|"
    rf"indirimli|zamlı|zamli|discount|increase|decrease|markup)", re.I)
_TIME_RE = re.compile(r"(\d{1,2})[:.](\d{2})")


def _solve_ratio_discount_time(normalized: str, english: bool) -> Optional[dict]:
    # --- proportion: "2:3 = 4:x" or "2:3 = x:6" --------------------------
    prop = _PROPORTION_RE.search(normalized)
    if prop:
        try:
            a = _parse_number(prop.group(1))
            b = _parse_number(prop.group(2))
            c_raw, d_raw = prop.group(3), prop.group(4)
            c_unknown = not re.fullmatch(_NUM_TOKEN, c_raw)
            d_unknown = not re.fullmatch(_NUM_TOKEN, d_raw)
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
            rf"({_NUM_TOKEN})\s*(dakika|saat|minute|minutes|hour|hours)\s*"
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
    text_result = _solve_text_analysis(normalized, english, raw=raw)
    if text_result is not None:
        return text_result
    conversion_result = _solve_unit_conversion(normalized, english)
    if conversion_result is not None:
        return conversion_result
    formula_result = _solve_science_formula(normalized, english)
    if formula_result is not None:
        return formula_result
    fraction_result = _solve_fraction(normalized, english)
    if fraction_result is not None:
        return fraction_result
    equation_result = _solve_equation(normalized, english)
    if equation_result is not None:
        return equation_result
    percent_result = _solve_percent(normalized, english)
    if percent_result is not None:
        return percent_result
    interest_result = _solve_interest(normalized, english)
    if interest_result is not None:
        return interest_result
    geometry_result = _solve_geometry(normalized, english)
    if geometry_result is not None:
        return geometry_result
    physics_result = _solve_physics(normalized, english)
    if physics_result is not None:
        return physics_result
    temperature_result = _solve_temperature(normalized, english)
    if temperature_result is not None:
        return temperature_result
    list_result = _solve_number_list(normalized, english)
    if list_result is not None:
        return list_result
    prop_result = _solve_number_properties(normalized, english)
    if prop_result is not None:
        return prop_result
    ratio_result = _solve_ratio_discount_time(normalized, english)
    if ratio_result is not None:
        return ratio_result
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
