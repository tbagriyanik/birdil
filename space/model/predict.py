"""Prediction helpers with chunking for inputs longer than the model limit."""

import torch

from model.normalize import normalize_text
from model.small_lm import build_attention_mask


def split_text_chunks(text: str, max_chars: int):
    """Split long text into windows, keeping the question mark in the last one.

    A classifier reads a whole question, so the closing question mark (and the
    final clause that carries the actual yes/no ask) must not land in an early
    chunk that then carries no signal. Plain word-wrapping left e.g. "... güzel
    mi?" in a later chunk than the reasoning around it, which made long questions
    collapse to unsure. We therefore anchor the last window at the end of the
    text and let earlier windows absorb the leading context.
    """
    normalized = normalize_text(text)
    if len(normalized) <= max_chars:
        return [normalized]

    words = normalized.split()
    # Build right-to-left so the final clause always stays in the last chunk.
    chunks = []
    current = ""
    for word in reversed(words):
        while len(word) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(word[-max_chars:])
            word = word[:-max_chars]
        candidate = f"{word} {current}".strip()
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = word
    if current:
        chunks.append(current)
    chunks.reverse()
    return chunks or [""]


def predict_text(text, model, tokenizer, device="cpu"):
    normalized = normalize_text(text)
    max_chars = tokenizer.max_len - 2
    chunks = split_text_chunks(normalized, max_chars)
    probability_sum = None
    total_weight = 0
    token_count = 0
    for chunk in chunks:
        ids = torch.tensor([tokenizer.encode(chunk)], dtype=torch.long, device=device)
        mask = build_attention_mask(ids, tokenizer.pad_id)
        with torch.inference_mode():
            _, probs = model.predict(ids, mask)
        values = probs[0].tolist()
        weight = len(chunk) or 1
        if probability_sum is None:
            probability_sum = [value * weight for value in values]
        else:
            probability_sum = [
                a + b * weight for a, b in zip(probability_sum, values)
            ]
        total_weight += weight
        token_count += int(mask.sum().item())
    probabilities = [value / total_weight for value in probability_sum]
    label = int(max(range(len(probabilities)), key=lambda i: probabilities[i]))
    return label, probabilities, token_count, len(chunks) > 1