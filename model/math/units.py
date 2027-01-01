"""Unit and temperature conversion."""

import re
from typing import Optional

from .parser import _parse_number, _text_result, _decimal, _nearest_number, _claim_result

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

_TEMP_WORDS = {
    "santigrat": "c", "celsius": "c", "centigrade": "c", "celsiusderece": "c",
    "fahrenheit": "f", "kelvin": "k",
}
_TEMP_MENTION_RE = re.compile(
    r"santigrat|celsius|centigrade|fahrenheit|kelvin|°\s*([cfk])\b|\b([cfk])\s*derece",
    re.IGNORECASE,
)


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
