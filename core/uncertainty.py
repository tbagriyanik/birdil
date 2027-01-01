"""Uncertainty detection: inputs the system should refuse to guess on.

Two families of patterns:

* ``live_data`` — questions that need real-time or external knowledge
  (weather, exchange rates, scores, news, prices). The classifier cannot know
  these, so they are routed to ``bilmiyorum/unsure`` and the optional web
  research block can fill the gap.
* ``ambiguity`` — phrasing that is genuinely not a yes/no question
  (possibility particles like "olabilir mi?", "acaba", stacked questions).

``detect_uncertainty`` returns a ``(reason_key, needs_web)`` tuple or ``None``.
Reason keys are translated by the caller via ``reason_text``.
"""

import re

_LIVE_DATA_RE = re.compile(
    r"(hava\s+durumu|hava\s+nasıl|meteoroloji|borsa|borsada|döviz|doviz|"
    r"dolar|euro|sterlin|altın\s+fiyat|altin\s+fiyat|gram\s+altın|"
    r"bitcoin|kripto|maç\s+skoru|mac\s+skoru|maç\s+sonucu|mac\s+sonucu|"
    r"canlı\s+skor|canli\s+skor|son\s+dakika|sondakika|haberler|gündem|gundem|"
    r"trafik\s+(?:durumu|yoğun)|deprem|sınav\s+tarihi|sinav\s+tarihi|"
    r"stock|exchange\s+rate|currency|gold\s+price|bitcoin|live\s+score|"
    r"match\s+result|breaking\s+news|traffic|weather\s+(?:forecast|today|now)|"
    r"what\s+time\s+is\s+it|current\s+time|time\s+now|how\s+much\s+is|"
    r"price\s+of|stock\s+price)",
    re.IGNORECASE,
)

# Possibility / hedged questions are not verifiable yes/no asks. The eval set
# labels "...olabilir mi?" as unsure, and "acaba" marks speculation.
_AMBIGUITY_RES = [
    # "...olabilir/yağabilir mi/mıyım/misiniz?" — possibility questions are
    # speculative; the classifier cannot verify hypothetical outcomes.
    re.compile(r"\b\w*abilir\s+m[ıiuü]\w*\b", re.IGNORECASE),
    re.compile(r"\bacaba\b", re.IGNORECASE),
    re.compile(r"\b(?:perhaps|maybe)\b[^?]*\?\s*$", re.IGNORECASE),
]

_LIVE_REASONS = {
    "tr": "Gerçek zamanlı bilgi gerekiyor",
    "en": "Requires real-time information",
}
_AMBIGUITY_REASON = {
    "tr": "Soru belirsiz veya varsayımsal",
    "en": "Question is ambiguous or speculative",
}


def detect_live_data(text: str) -> bool:
    """True when the question needs current/external information."""
    return bool(_LIVE_DATA_RE.search(text or ""))


def detect_uncertainty(text: str):
    """Return ``(reason_text, needs_web)`` or ``None``.

    ``reason_text`` is a ``{"tr": ..., "en": ...}`` dict so callers pick the
    UI language; ``needs_web`` tells the frontend that web research may help.
    """
    value = (text or "").strip()
    if not value:
        return None
    if detect_live_data(value):
        return _LIVE_REASONS, True
    for pattern in _AMBIGUITY_RES:
        if pattern.search(value):
            return _AMBIGUITY_REASON, False
    return None
