"""Plane and solid geometry."""

import math
import re
from typing import Optional

from .parser import (
    _NUM_TOKEN_RE, _is_claim_number, _numbers_near, _claim_result,
    _text_result, _decimal,
)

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
