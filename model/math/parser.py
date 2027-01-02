"""Shared parsing helpers and result builders for the math engine.

This module has no imports from the other ``model.math`` modules, so it can
serve as the foundation for the domain modules (arithmetic, fractions,
equations, ...).
"""

import math
import re
from typing import Match, Optional

_NUM_PATTERN = r"-?\d+(?:[.,]\d+)?"
_NUM_TOKEN_RE = re.compile(r"(?<![\w/.,])-?\d+(?:[.,]\d+)?(?![\w])")
_CLAIM_PARTICLES_RE = re.compile(
    r"\s*(?:midir|mid|mı|mi|mu|mü|dır|dir|tir|tür|doğru|dogru|correct)\b"
)
_CLAIM_PARTICLE = (
    r"(?:miyim|mıyım|muyum|müyüm|misin|mısın|musun|müsün|miyiz|mıyız|muyuz|müyüz|"
    r"misiniz|mısınız|musunuz|müsünüz|midir|mıdır|mudur|müdür|miydi|mıydı|muydu|müydü|"
    r"mi|mı|mu|mü|değil|doğru\s+mu|yanlış\s+mu)"
)
_CLAIM_END_RE = re.compile(
    rf"({_NUM_PATTERN})\s*{_CLAIM_PARTICLE}\s*$",
    re.IGNORECASE,
)
_EQUALITY_RE = re.compile(
    r"^(?P<left>[a-z0-9_+\-*/().,\s×÷^]+?)\s*(?:=|==|eşittir|equal\s+to|equals?)\s*"
    r"(?P<right>-?(?:\d+(?:\.\d+)?|\.\d+))\s*$",
    re.IGNORECASE,
)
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
_CONTINUATION_RE = re.compile(
    r"^\s*(?P<operator>[+\-*/])\s*(?P<number>-?\d+(?:[.,]\d+)?)\s*(?:kaç.*)?$",
    re.IGNORECASE,
)


def _decimal(value: float) -> str:
    return format(value, ".12g")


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


def _division_by_zero_result() -> dict:
    result = _invalid_math_result()
    result["reason"] = "Sıfıra bölme yapılamaz"
    result["answer"] = "Hata: Sıfıra bölme yapılamaz"
    result["details"] = {"error": "division_by_zero"}
    return result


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
    # A solved equation is a deterministic result, not an unsure classifier
    # response. Keep genuinely unresolved text/math results as unsure.
    solved_equation = bool(details and details.get("variable")
                           and details.get("roots"))
    label_id = 0 if text_value or solved_equation else 2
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


def _is_claim_number(text: str, match: Match) -> bool:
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


def _claim_expected(normalized: str) -> Optional[float]:
    """Trailing claimed number in '... 25 midir?' style questions."""
    match = _CLAIM_END_RE.search(normalized)
    if match:
        try:
            return _parse_number(match.group(1))
        except ValueError:
            return None
    return None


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


def _numbers_near(text: str, match: Match, span: int = 45, count: int = 3):
    lo, hi = max(0, match.start() - span), min(len(text), match.end() + span)
    numbers = []
    for number in _NUM_TOKEN_RE.finditer(text, lo, hi):
        if _is_claim_number(text, number):
            continue
        numbers.append(_parse_number(number.group(0)))
        if len(numbers) >= count:
            break
    return numbers


_QUOTED_RE = re.compile(r"['\"“”‘’]([^'\"“”‘’]{1,80})['\"“”‘’]")


def _analysis_target(normalized: str, raw: str) -> Optional[str]:
    """Best-effort extraction of the word/phrase a question is about."""
    quoted = _QUOTED_RE.search(raw or normalized)
    if quoted:
        return quoted.group(1).strip()
    return None


def expand_math_continuation(text: str, pending: str = "", last_result: str = ""):
    """Expand calculator-style continuation input.

    Examples: ``56+`` -> pending, then ``+6`` -> ``56+6``; after that,
    ``+9`` uses the previous result automatically.
    """
    raw = str(text)
    value = raw.strip().rstrip("?!.")
    incomplete = _INCOMPLETE_RE.fullmatch(value)
    if incomplete:
        return incomplete.group("expression").strip() + incomplete.group("operator"), True

    continuation = _CONTINUATION_RE.fullmatch(value)
    if continuation:
        base = pending or last_result
        if base:
            number = continuation.group("number").replace(",", ".")
            operator = continuation.group("operator")
            # The pending expression already ends with the operator; avoid
            # producing "56++6" when the user repeats it ("+6").
            if base.endswith(operator):
                return f"{base}{number}", False
            return f"{base}{operator}{number}", False
    return raw, False
