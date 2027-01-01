"""Prediction helpers with chunking for inputs longer than the model limit."""

import re

import torch

from model.aggregator import ChunkAggregator
from model.normalize import normalize_text
from model.small_lm import build_attention_mask

# Characters of trailing context prepended to each chunk after the first, so a
# negation or qualifier at the end of one sentence still reaches the model
# together with the sentence it modifies.
CONTEXT_CHARS = 16

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _split_sentences(text: str):
    """Split on sentence boundaries while keeping the terminator attached."""
    return [part.strip() for part in _SENTENCE_SPLIT.split(text) if part.strip()]


def _word_wrap(text: str, budget: int):
    """Greedy left-to-right word windows; overlong words are hard-split."""
    budget = max(1, budget)
    chunks = []
    current = ""
    for word in text.split():
        while len(word) > budget:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(word[:budget])
            word = word[budget:]
        candidate = f"{current} {word}".strip()
        if len(candidate) <= budget:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = word
    if current:
        chunks.append(current)
    return chunks


def split_text_chunks(text: str, max_chars: int):
    """Split long text into windows of at most ``max_chars`` characters.

    Sentence boundaries are preferred so a chunk never ends mid-clause; a
    sentence that alone exceeds the budget falls back to word windows. Text
    without sentence punctuation uses plain word wrapping. The final sentence
    — which normally carries the actual yes/no ask and the question mark —
    is packed last, so it always lands in the last chunk.
    """
    normalized = normalize_text(text)
    if len(normalized) <= max_chars:
        return [normalized]

    sentences = _split_sentences(normalized)
    if len(sentences) <= 1:
        return _word_wrap(normalized, max_chars) or [normalized]

    chunks = []
    current = ""
    for sentence in sentences:
        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            chunks.append(current)
            current = ""
        if len(sentence) <= max_chars:
            current = sentence
        else:
            chunks.extend(_word_wrap(sentence, max_chars))
    if current:
        chunks.append(current)
    return chunks or [""]


def _context_tail(text: str, context_chars: int) -> str:
    """Last ``context_chars`` of ``text``, trimmed to start on a word boundary."""
    if context_chars <= 0 or not text:
        return ""
    start = max(0, len(text) - context_chars)
    tail = text[start:]
    # When the window opens mid-word, drop the partial first word so the
    # context prefix does not look like a corrupted token to the model.
    if (start > 0 and not text[start - 1].isspace()
            and not tail[0].isspace()):
        space = tail.find(" ")
        if space != -1:
            tail = tail[space + 1 :]
    return tail.strip()


def long_input_chunks(text, tokenizer, context_chars=CONTEXT_CHARS):
    """Return ``(content_chunk, model_input)`` pairs for the LM.

    ``model_input`` is what is actually encoded: each chunk after the first
    gets a short context tail from the previous chunk prepended, so negations
    and qualifiers are not evaluated in isolation. ``content_chunk`` is the
    raw chunk text used for aggregation weights.
    """
    normalized = normalize_text(text)
    max_chars = tokenizer.max_len - 2
    if len(normalized) <= max_chars:
        return [(normalized, normalized)]

    # Reserve room for the context prefix on every chunk after the first.
    budget = max(8, max_chars - context_chars - 1)
    chunks = split_text_chunks(normalized, budget)

    pairs = []
    for index, chunk in enumerate(chunks):
        model_input = chunk
        if index > 0:
            allowed = max_chars - len(chunk) - 1
            tail = _context_tail(chunks[index - 1],
                                 min(context_chars, max(0, allowed)))
            if tail:
                model_input = f"{tail} {chunk}"
        pairs.append((chunk, model_input))
    return pairs


def predict_text(text, model, tokenizer, device="cpu", context_chars=CONTEXT_CHARS):
    normalized = normalize_text(text)
    pairs = long_input_chunks(normalized, tokenizer, context_chars)
    is_chunked = len(pairs) > 1

    chunk_infos = []
    token_count = 0
    for chunk, model_input in pairs:
        ids = torch.tensor([tokenizer.encode(model_input)], dtype=torch.long,
                           device=device)
        mask = build_attention_mask(ids, tokenizer.pad_id)
        with torch.inference_mode():
            _, probs = model.predict(ids, mask)
        chunk_infos.append((probs[0].tolist(), len(chunk) or 1))
        token_count += int(mask.sum().item())

    if is_chunked:
        aggregator = getattr(model, "_aggregator", None)
        if isinstance(aggregator, ChunkAggregator):
            probabilities = aggregator.combine(
                chunk_infos, device=device,
                temperature=getattr(model, "temperature", 1.0) or 1.0)
        else:
            total_weight = sum(weight for _, weight in chunk_infos)
            probabilities = [
                sum(probs[c] * weight for probs, weight in chunk_infos)
                / total_weight
                for c in range(len(chunk_infos[0][0]))
            ]
    else:
        probabilities = chunk_infos[0][0]
    label = int(max(range(len(probabilities)), key=lambda i: probabilities[i]))
    return label, probabilities, token_count, is_chunked
