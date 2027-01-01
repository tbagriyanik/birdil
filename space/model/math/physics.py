"""Physics: Ohm's law, kinematics, thermodynamics and science formulas."""

import math
import re
from typing import Optional

from .parser import (
    _NUM_TOKEN_RE, _is_claim_number, _claim_result, _text_result,
    _decimal, _invalid_math_result, _parse_number,
)

_FORMULAS = {
    "speed": re.compile(
        r"^(?P<distance>-?\d+(?:\.\d+)?)\s*m\s*/\s*(?P<time>-?\d+(?:\.\d+)?)\s*s$"
    ),
    "density": re.compile(
        r"^(?P<mass>-?\d+(?:\.\d+)?)\s*g\s*/\s*(?P<volume>-?\d+(?:\.\d+)?)\s*ml$"
    ),
}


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
