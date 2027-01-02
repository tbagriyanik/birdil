"""Deterministic solvers for arithmetic, unit, science, and word questions.

The engine previously lived in a single ``model/math_solver.py`` module. It is
now split into domain modules:

    arithmetic.py   - expression evaluation, number lists/properties,
                      ratios, discounts, clock arithmetic
    equations.py    - linear and quadratic equations in one variable
    percentages.py  - percent and interest calculations
    fractions.py    - exact fraction arithmetic
    geometry.py     - plane and solid geometry
    physics.py      - Ohm's law, kinematics, thermodynamics, science formulas
    units.py        - unit and temperature conversion
    text_analysis.py- word counts, letters, frequency, reverse, palindrome
    parser.py       - shared parsing helpers and result builders

``solve_math_text`` and ``expand_math_continuation`` remain the public API.
"""

from typing import Optional

from .parser import expand_math_continuation

from .arithmetic import (
    _apply_trig_degrees, _safe_eval, _solve_number_list,
    _solve_number_properties, _solve_ratio_discount_time,
)
from .equations import _solve_equation
from .fractions import _solve_fraction
from .geometry import _solve_geometry
from .percentages import _solve_percent, _solve_interest
from .physics import _solve_physics, _solve_science_formula
from .text_analysis import _solve_text_analysis, _solve_word_question
from .units import _solve_temperature, _solve_unit_conversion
from .parser import (
    _invalid_math_result, _division_by_zero_result, _parse_number, _result_text,
    _EQUALITY_RE, _MATH_FUNCTION_RE, _MATH_NO_EQ_RE, _MATH_RESULT_SUFFIX_RE,
)

import ast
import math
import re

_CLAIM_PARTICLE = r"(?:\s+(?:mi|mı|mu|mü))?"
_NEGATED_CLAIM_RE = re.compile(
    r"\s+(?:"
    r"(?:doğru|dogru)\s+(?:değil|degil)" + _CLAIM_PARTICLE +
    r"|(?:değil|degil)" + _CLAIM_PARTICLE +
    r"|(?:yanlış|yanlis)" + _CLAIM_PARTICLE +
    r"|not\s+true|false"
    r"|incorrect" + _CLAIM_PARTICLE +
    r")\s*\??$",
    re.IGNORECASE,
)
_POSITIVE_CLAIM_RE = re.compile(
    r"\s+(?:doğru|dogru|correct|true)" + _CLAIM_PARTICLE + r"\s*\??$",
    re.IGNORECASE,
)


def _split_claim_suffix(text: str) -> tuple:
    """Strip a trailing 'doğru mu / değil mi / false' claim suffix.

    Returns ``(core_text, negated)``. The equality solver evaluates the
    underlying statement and flips the yes/no answer for negated claims.
    """
    match = _NEGATED_CLAIM_RE.search(text)
    if match:
        return text[:match.start()].rstrip(), True
    match = _POSITIVE_CLAIM_RE.search(text)
    if match:
        return text[:match.start()].rstrip(), False
    return text, False


def solve_math_text(text: str) -> Optional[dict]:
    """Return a deterministic result for a supported arithmetic question.

    Returns None when the text is not a supported arithmetic question.
    """
    raw = str(text).strip().rstrip("?!.")
    normalized = (raw.lower().replace("×", "*").replace("÷", "/")
                  .replace("^", "**"))
    # x/X and a spaced dot are multiplication symbols; an unspaced dot stays
    # available for decimal numbers such as 2.5.
    normalized = re.sub(r"(?<=\d)\s*x\s*(?=\d)", "*", normalized)
    normalized = re.sub(r"(?<=\d)\s+\.\s+(?=\d)", "*", normalized)
    english = bool(re.search(
        r"\b(what\s+is|how\s+much|how\s+many|is|equals?|in|to|does|contain)\b",
        normalized,
    ))
    normalized = normalized.replace("π", "pi")
    normalized = re.sub(
        r"\b(sin|cos|tan|asin|acos|atan|sqrt|abs|floor|ceil|round|log10|log|exp|random|pi|e)\b",
        lambda match: match.group(0).upper(),
        normalized,
    )
    word_result = _solve_word_question(normalized, english, raw=raw)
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
    # Mathematical constants are valid in bare expressions too: ``pi``,
    # ``2*pi`` and ``e^1``.
    if not result_match and re.fullmatch(r"\s*[0-9a-z_+\-*/().,\s×÷^]+\s*", normalized, re.I):
        if re.search(r"\b(pi|e)\b", normalized, re.I):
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
            eval_expression = _apply_trig_degrees(expression)
            calculated = _safe_eval(
                ast.parse(eval_expression, mode="eval").body)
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
        except ZeroDivisionError:
            return _division_by_zero_result()
        except (SyntaxError, ValueError, TypeError, OverflowError):
            if not _MATH_FUNCTION_RE.search(expression):
                return None
            return _invalid_math_result()

    word_result = _solve_word_question(normalized, english, raw=raw)
    if word_result is not None:
        return word_result
    conversion_result = _solve_unit_conversion(normalized, english)
    if conversion_result is not None:
        return conversion_result
    formula_result = _solve_science_formula(normalized, english)
    if formula_result is not None:
        return formula_result
    claim_core, negated = _split_claim_suffix(normalized)
    claim_core = re.sub(
        r"\b(is|mi|mı|mu|mü|midir|mıdır|mudur|müdür|m|mid|mıd|mud|müd)\b",
        " ", claim_core,
    )
    claim_core = re.sub(r"\s+", " ", claim_core).strip()
    match = _EQUALITY_RE.match(claim_core)
    if not match and _MATH_FUNCTION_RE.search(claim_core):
        match = re.match(
            r"^(?P<left>.+?)\s*(?:=|==)\s*(?P<right>-?(?:\d+(?:\.\d+)?|\.\d+))$",
            claim_core,
        )
    if not match:
        # Try the "a op b c" pattern without equals sign
        match = _MATH_NO_EQ_RE.match(claim_core)
        if not match:
            return None

    left_text = match.group("left").strip()
    right_text = match.group("right").strip()
    probs = [0.0, 0.0, 0.0]
    try:
        left_eval = _apply_trig_degrees(left_text)
        calculated = _safe_eval(
            ast.parse(left_eval, mode="eval").body)
        expected = _parse_number(right_text)
        correct = math.isclose(calculated, expected, rel_tol=1e-9, abs_tol=1e-9)
        label_id = 0 if correct != negated else 1
        probs[label_id] = 1.0
        answer = _result_text(label_id, english)
        reason = (f"{calculated:g} {'=' if correct else '≠'} {expected:g}")
        if negated:
            reason = (f"ifade {calculated:g} {'=' if correct else '≠'} {expected:g}; "
                      f"'değil mi' sorusu "
                      f"{'evet' if not correct else 'hayır'}")
        return {
            "label_id": label_id,
            "label": "evet/yes" if label_id == 0 else "hayır/no",
            "display_label": ("Evet" if label_id == 0 else "Hayır")
            if not english else ("Yes" if label_id == 0 else "No"),
            "confidence": 1.0,
            "below_threshold": False,
            "raw_label_id": label_id,
            "forced_prediction": False,
            "probs": [{"id": i, "name": n, "prob": probs[i]}
                      for i, n in enumerate(("evet/yes", "hayır/no", "bilmiyorum/unsure"))],
            "reason": reason,
            "answer": answer,
            "answer_is_result": False,
            "answer_type": "text",
            "text_result": False,
            "details": {"claim_negated": negated},
            "yes_no_answer": answer,
            "math": True,
            "math_result": False,
            "expression": left_text,
            "tokens_per_sec": 0.0,
            "is_question": True,
        }
    except ZeroDivisionError:
        return _division_by_zero_result()
    except (SyntaxError, ValueError, TypeError, OverflowError):
        return _invalid_math_result()


__all__ = ["expand_math_continuation", "solve_math_text"]
