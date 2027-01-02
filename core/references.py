"""Follow-up reference resolution for conversational questions.

Short anaphoric follow-ups ("ya yarın?", "peki pencere?", "what about
tomorrow?", "tersi?") are rewritten against the previous question before
they reach the math solver or the model, so the classifier sees a complete
standalone question. Resolution is deterministic and conservative: it only
fires on explicit follow-up markers and returns ``None`` otherwise.
"""

import re

# Question particles / tag endings stripped to recover the question core.
_TR_PARTICLE_RE = re.compile(
    r"\s*(?:değil\s+)?(?P<particle>mı|mi|mu|mü|mısın|misin|musun|müsün|"
    r"mıyım|miyim|muyum|müyüm|mıyız|miyiz|muyuz|müyüz|"
    r"mısınız|misiniz|musunuz|müsünüz|midir|mıdır|mudur|müdür|mi|mu|mı|mü)"
    r"\s*\??\s*$",
    re.IGNORECASE,
)

_FOLLOW_UP_RE = re.compile(
    r"^\s*(?:peki\s+ya|ya\s+peki|peki|ya|devam(?:ı|i)?|ayrıca|başka|"
    r"what\s+about|how\s+about|what\s+if|instead\s+of|about|"
    r"and|same\s+for|same\s+with)\b[\s:,–—-]*(?P<rest>.*)$",
    re.IGNORECASE,
)

_TOPIC_FOLLOW_UP_RE = re.compile(
    r"^\s*(?P<rest>.+?)\s+(?:peki|için\s+de\s+geçerli\s+mi|için\s+aynı\s+mı|"
    r"de\s+mi|da\s+mı|yerine)\s*\??\s*$",
    re.IGNORECASE,
)

_TIME_WORDS_TR = ("bugün", "yarın", "dün")
_TIME_WORDS_EN = ("today", "tomorrow", "yesterday")

_SAME_AS_RE = re.compile(
    r"^\s*aynısı\s+(?P<rest>.+?)\s+için\s*\??\s*$", re.IGNORECASE)

_NEGATION_RE = re.compile(
    r"^\s*(?:peki\s+ya|peki|ya|onun)?\s*(?:tersi|tersini|tersine|"
    r"the\s+opposite|opposite)\s*\??\s*$",
    re.IGNORECASE,
)

_PRONOUN_RE = re.compile(
    r"^(?:o|bu|şu|onun|ona|buna|şuna|it|that|this)"
    r"(?:\s+(?:için|içinde|de|da|hakkında))?\s*\??$",
    re.IGNORECASE,
)

_TRAILING_FILLER_RE = re.compile(
    r"\s+(?:için|içinde|hakkında|de|da|bile)$", re.IGNORECASE)

_EN_AUX_RE = re.compile(
    r"^(is|are|was|were|do|does|did|can|could|will|would|should|"
    r"has|have|had)\b", re.IGNORECASE)


def _tr_particle_for(core: str) -> str:
    """Vowel-harmonized yes/no particle for a Turkish core phrase."""
    vowels = [c for c in core.lower() if c in "aeıioöuü"]
    if not vowels:
        return "mi"
    last = vowels[-1]
    if last in "aı":
        return "mı"
    if last in "ei":
        return "mi"
    if last in "ou":
        return "mu"
    return "mü"


def _clean_content(rest: str) -> str:
    rest = rest.strip().strip("?!.,;:").strip()
    rest = _TRAILING_FILLER_RE.sub("", rest).strip()
    return re.sub(r"\s+", " ", rest)


def _split_tr_question(question: str):
    """Return ``(core, particle)`` for a Turkish-style question."""
    match = _TR_PARTICLE_RE.search(question)
    if match:
        core = question[:match.start()].strip().rstrip("?").strip()
        return core, match.group("particle").lower()
    return question.strip().rstrip("?").strip(), None


def _rewrite_with_content(previous: str, content: str):
    """Build a standalone question by fronting ``content`` into ``previous``."""
    core, _particle = _split_tr_question(previous)
    if not core:
        return None
    core = core.lower()
    content_l = content.lower()
    # Replace leading time words instead of stacking e.g. "yarın bugün ..."
    if content_l in _TIME_WORDS_TR:
        for tw in _TIME_WORDS_TR:
            if core.startswith(tw + " "):
                core = core[len(tw) + 1:].strip()
                break
    elif content_l in _TIME_WORDS_EN:
        for tw in _TIME_WORDS_EN:
            if core.startswith(tw + " "):
                core = core[len(tw) + 1:].strip()
                break
    # Turkish-style particle at the end means the previous question was TR.
    if _particle is not None:
        particle = _tr_particle_for(core)
        return f"{content} {core} {particle}?"
    # English-style: keep the leading auxiliary, drop it from the core.
    aux_match = _EN_AUX_RE.match(core)
    if aux_match:
        aux = aux_match.group(1).lower()
        remainder = core[aux_match.end():].strip()
        return f"{aux} {content} {remainder}?".replace("  ", " ")
    return f"{content} {core}?"


def _negate_question(previous: str):
    core, particle = _split_tr_question(previous)
    if not core:
        return None
    core = core.lower()
    if particle is not None:
        return f"{core} değil {_tr_particle_for(core)}?"
    aux_match = _EN_AUX_RE.match(core)
    if aux_match:
        aux = aux_match.group(1).lower()
        remainder = core[aux_match.end():].strip()
        return f"{aux} not {remainder}?".replace("  ", " ")
    return None


def resolve_followup(text: str, context) -> str:
    """Rewrite a follow-up question against ``context.last_question``.

    Returns the resolved standalone question, or ``None`` when ``text`` is
    not a recognizable follow-up (or there is no previous question).
    """
    previous = getattr(context, "last_question", "") or ""
    if not previous:
        return None
    stripped = str(text).strip()

    if _NEGATION_RE.match(stripped):
        return _negate_question(previous)

    content = None
    same = _SAME_AS_RE.match(stripped)
    if same:
        content = _clean_content(same.group("rest"))
    else:
        match = _FOLLOW_UP_RE.match(stripped)
        if match:
            content = _clean_content(match.group("rest"))
        else:
            topic = _TOPIC_FOLLOW_UP_RE.match(stripped)
            if topic:
                content = _clean_content(topic.group("rest"))
    if content is None:
        return None
    if not content or _PRONOUN_RE.match(content):
        # "peki ya?", "ya o?" style repeats: re-ask the previous question.
        return previous
    return _rewrite_with_content(previous, content)
