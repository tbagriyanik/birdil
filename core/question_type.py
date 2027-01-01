"""Heuristic question-type detection shared by the CLI and web UI.

The classifier only knows evet/hayır/bilmiyorum; this module labels *what kind*
of question was asked so frontends can show it and future routing can use it.
Types: ``math``, ``unit``, ``text``, ``live_data``, ``yes_no``, ``open``,
``statement``, ``unknown``.
"""

import re

from core.uncertainty import detect_live_data

_WORD_ANALYSIS_RE = re.compile(
    r"\b(kelime\w*|harf\w*|sesli|ünsüz|unsuz|vowel\w*|consonant\w*|letter\w*|"
    r"letters|word\w*|palindrom\w*|ters\s+çevir|reverse|içeriyor|iceriyor|"
    r"contain\w*|içerir|icerir)\b",
    re.IGNORECASE,
)
_UNIT_RE = re.compile(
    r"\b(km|m|cm|mm|kg|g|mg|saat|dakika|saniye|metre|kilometre|gram|"
    r"litre|mililitre|m2|cm2|km2|metrekare|hektar|dönüm|donum|mph|km/h|"
    r"m/s|°?c|fahrenheit|fahrenhayt|kelvin)\b",
    re.IGNORECASE,
)
_WH_RE = re.compile(
    r"\b(ne|nerede|nasıl|niçin|neden|kim|hangi|kaç|kime|ne zaman|"
    r"what|where|how|why|who|which|when|whose)\w{0,4}\b",
    re.IGNORECASE,
)
_YESNO_RE = re.compile(
    r"\b(mı|mi|mu|mü|midir|mıdır|mudur|müdür|değil|degil|"
    r"is|are|was|were|do|does|did|can|could|will|would|should|has|have|"
    r"am|ain't|isn't|aren't|don't|doesn't|didn't|won't|can't)\b",
    re.IGNORECASE,
)


def detect_question_type(text: str) -> str:
    """Return a coarse type label for ``text`` (never raises)."""
    value = (text or "").strip()
    if not value:
        return "unknown"
    normalized = value.lower()

    if detect_live_data(value):
        return "live_data"
    # Digits with an operator/equality, percentages or ratios -> math.
    if re.search(r"\d\s*[-+*/×÷^=]|%\s*\d|\d\s*%|\d+\s*:\s*\d+|yüzde|"
                 r"percent", normalized):
        return "math"
    if _UNIT_RE.search(normalized) and re.search(r"\d", normalized):
        return "unit"
    if _WORD_ANALYSIS_RE.search(normalized):
        return "text"
    if not normalized.endswith("?"):
        return "statement"
    if _WH_RE.search(normalized):
        return "open"
    if _YESNO_RE.search(normalized):
        return "yes_no"
    return "unknown"
