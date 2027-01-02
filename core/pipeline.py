"""Shared prediction pipeline used by both the CLI and the web UI.

Order of operations (single source of truth):
    pending math continuation -> deterministic math solver -> small LM
    -> conflict check against memory -> min_confidence gate -> optional forced prediction -> memory update
"""

import re
import threading
import time

from model.math_solver import expand_math_continuation, solve_math_text
from model.predict import extract_primary_question, predict_text

from core.context import ConversationContext
from core.question_type import detect_question_type
from core.references import resolve_followup
from core.responses import get_varied_response
from core.uncertainty import detect_uncertainty
from model.versioning import read_version

_IDENTITY_RE = re.compile(
    r"\b(adın ne|ismin ne|sen kimsin|model(?:in)? ne|what(?:'s| is) your name|"
    r"who are you|tell me about yourself|özelliklerin neler|ozelliklerin neler|"
    r"model özellikleri|model ozellikleri)\b", re.IGNORECASE)


def _identity_result(query: str, model) -> dict | None:
    if not _IDENTITY_RE.search(query or ""):
        return None
    metadata = read_version("runs/small_lm")
    version = metadata.get("version") or "bilinmiyor"
    answer = (
        "Ben birdil'im. Türkçe ve İngilizce metinleri evet/yes, hayır/no veya "
        "bilmiyorum/unsure sınıflarına ayıran küçük bir Transformer modeliyim. "
        f"Sürümüm {version}; modelim yaklaşık 576 bin parametreli, "
        "karakter tabanlı tokenizer ve 128 boyutlu, 4 katmanlı Transformer "
        "kullanıyor. Matematik ve birim dönüşümleri için güvenli bir çözümcü, "
        "uzun metinler için soru cümlesini odaklayan bir parça işleme katmanı, "
        "oturum hafızası ve isteğe bağlı web araştırması desteğim var."
    )
    return {"label_id": UNSURE_LABEL_ID, "label": "bilmiyorum/unsure",
            "answer": answer, "question": query, "query": query,
            "question_type": "identity", "identity": True,
            "confidence": 1.0, "raw_label_id": UNSURE_LABEL_ID,
            "below_threshold": False, "forced_prediction": False,
            "elapsed": 0.0, "tokens_per_sec": 0.0,
            "probs": [{"name": "evet/yes", "prob": 0.0},
                      {"name": "hayır/no", "prob": 0.0},
                      {"name": "bilmiyorum/unsure", "prob": 1.0}],
            "memory_size": 0, "memory_limit": 0}

UNSURE_LABEL_ID = 2


def _localize_deterministic_result(result: dict, language: str) -> dict:
    """Apply the UI language to fixed yes/no labels from the math engine."""
    if language != "en":
        return result
    labels = {"Evet": "Yes", "Hayır": "No", "Bilmiyorum": "Unsure"}
    for key in ("answer", "display_label", "yes_no_answer"):
        value = result.get(key)
        if value in labels:
            result[key] = labels[value]
    return result


def should_show_web_results(result: dict, settings: dict) -> bool:
    """Single rule for when CLI and web UI show web research results.

    Web research is only useful when the model is genuinely unsure
    (bilmiyorum). Deterministic math results already have a definite
    answer, so they never need web search. Certain yes/no answers also
    do not need web search.
    """
    if not settings.get("web_research"):
        return False
    # Math results are deterministic calculations; no web research needed.
    if result.get("math") or result.get("math_result"):
        return False
    return (result.get("label_id") == UNSURE_LABEL_ID
            and result.get("needs_web", True))

# Simple stop words for conflict detection (Turkish/English question particles and common words)
_STOP_WORDS = {
    "mi", "mı", "mu", "mü", "mıdır", "midir", "muydu", "muydu", "ya", "ki",
    "is", "are", "was", "were", "will", "can", "could", "should", "would",
    "do", "does", "did", "the", "a", "an", "in", "on", "at", "to", "for",
    "ben", "sen", "o", "biz", "siz", "onlar", "i", "you", "he", "she", "it", "we", "they",
    "bir", "ve", "veya", "ve", "ya", "ile", "and", "or", "with",
}


def _extract_keywords(text: str) -> set:
    """Extract meaningful words from text, lowercased, punctuation stripped."""
    words = re.findall(r"\b\w+\b", text.lower())
    return {w for w in words if w not in _STOP_WORDS and len(w) > 1}


def _check_conflict(query: str, predicted_label_id: int, ctx: ConversationContext) -> tuple[bool, str]:
    """Check if the predicted yes/no conflicts with memory about the same subject.
    Returns (conflict_detected, conflict_reason)."""
    if predicted_label_id == UNSURE_LABEL_ID:
        return False, ""
    predicted_label = {0: "evet/yes", 1: "hayır/no"}.get(predicted_label_id, "")
    if not predicted_label:
        return False, ""
    query_keywords = _extract_keywords(query)
    if not query_keywords:
        return False, ""
    for entry in ctx.memory:
        mem_label = entry.get("label", "")
        if mem_label not in ("evet/yes", "hayır/no"):
            continue
        # Conflict only if labels are opposite
        if mem_label == predicted_label:
            continue
        mem_keywords = _extract_keywords(entry.get("question", ""))
        # Check for meaningful overlap (at least one shared keyword)
        overlap = query_keywords & mem_keywords
        if overlap:
            # Conflict found
            return True, f"Önceki cevapla çelişiyor: {entry['question']} → {mem_label}"
    return False, ""


class Predictor:
    def __init__(self, model, tokenizer, device, label_names, context=None):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.label_names = label_names or {}
        self.context = context or ConversationContext()
        self._lock = threading.RLock()

    def bind(self, model, tokenizer, device, label_names):
        """Repoint the predictor at a new model instance (e.g. device swap)."""
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.label_names = label_names or {}

    def _name(self, label_id) -> str:
        return self.label_names.get(label_id, str(label_id))

    def _pending_result(self, expression: str) -> dict:
        return {
            "label_id": UNSURE_LABEL_ID,
            "label": self._name(UNSURE_LABEL_ID),
            "confidence": 1.0,
            "below_threshold": False,
            "probs": [],
            "reason": f"İşlem devam ediyor: {expression}",
            "answer": "İşlem devam ediyor",
            "answer_is_result": False,
            "pending_math": True,
            "pending_expression": expression,
            "math": True,
            "question_type": "math",
            "tokens_per_sec": 0.0,
        }

    def _uncertainty_result(self, text: str, reason: str,
                            needs_web: bool, ctx) -> dict:
        """Deterministic unsure answer for live-data or ambiguous inputs."""
        result = {
            "question": text,
            "label_id": UNSURE_LABEL_ID,
            "label": self._name(UNSURE_LABEL_ID),
            "raw_label_id": UNSURE_LABEL_ID,
            "forced_prediction": False,
            "confidence": 1.0,
            "below_threshold": False,
            "elapsed": 0.0,
            "tokens_per_sec": 0.0,
            "num_tokens": 0,
            "probs": [
                {"id": i, "name": self._name(i),
                 "prob": 1.0 if i == UNSURE_LABEL_ID else 0.0}
                for i in range(3)
            ],
            "reason": reason,
            "uncertainty_reason": reason,
            "needs_web": needs_web,
            "math": False,
        }
        ctx.remember(text, result["label"], result["confidence"])
        result["memory_size"] = ctx.memory_size
        result["memory_limit"] = ctx.memory_limit
        return result

    def predict(self, text: str, settings: dict, context=None) -> dict:
        with self._lock:
            ctx = context or self.context
            # Follow-ups ("ya yarın?", "what about tomorrow?") are rewritten
            # against the previous question so every stage sees a complete
            # standalone question. The original text stays in ``question``.
            followup_query = resolve_followup(text, ctx) or text
            reference_resolved = followup_query != text
            identity = _identity_result(followup_query, self.model)
            if identity is not None:
                identity["question"] = text
                identity["reference_resolved"] = reference_resolved
                identity["memory_size"] = ctx.memory_size
                identity["memory_limit"] = ctx.memory_limit
                return identity
            math_text, is_pending = expand_math_continuation(
                followup_query, ctx.pending_math, ctx.last_math_result)
            if is_pending:
                ctx.pending_math = math_text
                return self._pending_result(math_text)

            # Long messages usually contain filler plus one real question.
            # Classify that question, but keep the original text for display.
            # Math is checked on the full text first so expressions spread
            # across a long message still solve.
            effective_query = math_text
            extracted_question = None
            if solve_math_text(effective_query) is None:
                extracted_question = extract_primary_question(effective_query)
                if extracted_question is not None:
                    effective_query = extracted_question

            math_result = solve_math_text(effective_query)
            if math_result is not None:
                _localize_deterministic_result(
                    math_result, settings.get("language", "tr"))
                ctx.pending_math = ""
                if math_result.get("answer_is_result"):
                    ctx.last_math_result = math_result.get("answer", "")
                math_result["question"] = text
                math_result["query"] = effective_query
                math_result["reference_resolved"] = reference_resolved
                math_result["extracted_question"] = extracted_question
                math_result["extracted_question_used"] = (
                    extracted_question is not None)
                ctx.remember(effective_query,
                             math_result["label"], math_result["confidence"])
                math_result["memory_size"] = ctx.memory_size
                math_result["memory_limit"] = ctx.memory_limit
                math_result["question_type"] = detect_question_type(effective_query)
                return math_result

            # Live-data and ambiguous inputs are refused deterministically:
            # the classifier cannot know them, so guessing would be noise.
            uncertainty = detect_uncertainty(effective_query)
            if uncertainty is not None:
                reason, needs_web = uncertainty
                lang = settings.get("language", "tr")
                localized = reason.get(lang) or reason.get("tr", "")
                result = self._uncertainty_result(effective_query, localized,
                                                  needs_web, ctx)
                result["question"] = text
                result["query"] = effective_query
                result["reference_resolved"] = reference_resolved
                result["extracted_question"] = extracted_question
                result["extracted_question_used"] = (
                    extracted_question is not None)
                result["question_type"] = detect_question_type(effective_query)
                result["answer"] = get_varied_response(UNSURE_LABEL_ID, text)
                return result

            start = time.perf_counter()
            raw_label_id, probs, num_tokens, _ = predict_text(
                effective_query, self.model, self.tokenizer, self.device)
            elapsed = max(time.perf_counter() - start, 1e-6)
            threshold = float(settings.get("min_confidence", 0.0))
            confidence = float(probs[raw_label_id])
            below_threshold = confidence < threshold
            # The threshold is an actual decision rule: uncertain predictions
            # become the explicit unsure class instead of a warning.
            label_id = UNSURE_LABEL_ID if below_threshold else raw_label_id
            forced_prediction = False
            if settings.get("force_prediction", False) and (
                    below_threshold or raw_label_id == UNSURE_LABEL_ID):
                label_id = 0 if probs[0] >= probs[1] else 1
                confidence = float(probs[label_id])
                forced_prediction = True

            # Conflict check against memory: if the predicted yes/no contradicts
            # a previous answer about the same subject, override to unsure.
            conflict_detected, conflict_reason = _check_conflict(
                effective_query, label_id, ctx)
            if conflict_detected:
                label_id = UNSURE_LABEL_ID
                forced_prediction = False
                below_threshold = False

            result = {
                "question": text,
                "query": effective_query,
                "reference_resolved": reference_resolved,
                "extracted_question": extracted_question,
                "extracted_question_used": extracted_question is not None,
                "label_id": label_id,
                "label": self._name(label_id),
                "raw_label_id": raw_label_id,
                "forced_prediction": forced_prediction,
                "confidence": confidence,
                "below_threshold": below_threshold,
                "elapsed": elapsed,
                "tokens_per_sec": num_tokens / elapsed,
                "num_tokens": num_tokens,
                "probs": [
                    {"id": i, "name": self._name(i), "prob": float(p)}
                    for i, p in enumerate(probs)
                ],
                "needs_web": label_id == UNSURE_LABEL_ID,
                "answer": get_varied_response(label_id, text),
            }
            if conflict_detected:
                result["conflict_reason"] = conflict_reason
                result["uncertainty_reason"] = conflict_reason
            ctx.remember(effective_query, result["label"], confidence)
            result["memory_size"] = ctx.memory_size
            result["memory_limit"] = ctx.memory_limit
            result["question_type"] = detect_question_type(effective_query)
            return result
