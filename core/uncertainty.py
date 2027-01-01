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
    # Common ASCII-only Turkish spellings and open-ended prompts.
    re.compile(r"\b(?:olabilir|olabilir mi|olmayabilir|acaba|nasil|neden|"
               r"ne yapalim|tahmin et|fikrim yok|bilmiyorum|emin degilim)\b",
               re.IGNORECASE),
]

# Open factual/WH questions cannot be answered by a yes/no classifier.
_OPEN_FACTUAL_RE = re.compile(
    r"\b(neresi|nerede|nedir|kimdir|kim|ne zaman|kaç|hangi|hangisi|nasıl|"
    r"neden|niçin|ne kadar|kaç tane|kaç yaşında|ne yapalım|ne yapalim|"
    r"what|where|who|when|which|how much|how many|how old|why|how)\b",
    re.IGNORECASE,
)
# Short noun-phrase lookups like "türkiye başkenti", "python creator".
_LOOKUP_RE = re.compile(
    r"\b(başkent\w*|capital|kurucu\w*|founder|anlamı|meaning|tanımı|"
    r"definition|merkez\w*|başkanı|president|nüfus\w*|population)\b",
    re.IGNORECASE,
)

_LIVE_REASONS = {
    "tr": "Gerçek zamanlı bilgi gerekiyor",
    "en": "Requires real-time information",
}
_AMBIGUITY_REASON = {
    "tr": "Soru belirsiz veya varsayımsal",
    "en": "Question is ambiguous or speculative",
}
_OPEN_FACTUAL_REASON = {
    "tr": "Bu soru kısa bir bilgi cevabı gerektiriyor; web araştırması denenebilir",
    "en": "This question needs a factual answer; web research may help",
}


def detect_live_data(text: str) -> bool:
    """True when the question needs current/external information."""
    return bool(_LIVE_DATA_RE.search(text or ""))


_MATHISH_RE = re.compile(
    r"\d\s*[-+*/×÷^=]|%\s*\d|\d\s*%|\d+\s*:\s*\d+|"
    r"\b(kaç eder|how much is|what is \d|calculate|solve|evaluate)\b",
    re.IGNORECASE,
)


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
    # Math/text-calculation questions are handled by the solver, not web.
    if _MATHISH_RE.search(value):
        return None
    # Open factual questions are outside the yes/no classifier's scope.
    if _OPEN_FACTUAL_RE.search(value):
        return _OPEN_FACTUAL_REASON, True
    # Short factual lookup phrases (e.g. "türkiye başkenti") without a question mark.
    tokens = value.split()
    # A lookup phrase without punctuation ("türkiye başkenti") is open
    # factual.  A complete yes/no question ("Türkiye'nin başkenti Ankara mı?")
    # must still reach the classifier.
    if "?" not in value and len(tokens) <= 5 and _LOOKUP_RE.search(value):
        return _OPEN_FACTUAL_REASON, True
    return None
