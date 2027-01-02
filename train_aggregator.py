"""Train the learned chunk aggregator used for long inputs.

Builds synthetic long texts from TRAIN_DATA — real questions wrapped in filler
sentences and distractor questions — runs the base LM over the same
sentence-aware chunks that ``predict_text`` produces, and fits a small MLP that
maps per-chunk probabilities to the final label. The result is saved as
``aggregator.pt`` next to the model; ``load_model`` picks it up automatically
and ``predict_text`` falls back to the weighted average when it is absent.

Re-run this script whenever the base model is retrained.
"""

import argparse
import os
import random
import sys

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.dataset import TRAIN_DATA
from model.aggregator import (NUM_CLASSES, NUM_SLOTS, ChunkAggregator,
                              build_aggregation_features)
from model.predict import long_input_chunks
from model.small_lm import (build_attention_mask, load_model, resolve_device)

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "runs", "small_lm")

STATEMENT_FILLERS = [
    "Bugün hava çok güzeldi ve dışarı çıkmak keyifliydi.",
    "Toplantı saat üçte başladı ve herkes zamanında katıldı.",
    "Dün pazardan biraz sebze ve meyve aldım.",
    "Çocuklar bahçede oynuyor ve çok mutlular.",
    "Akşam yemeği hazırlandı, sofraya oturabiliriz.",
    "Dün akşam film izledik ve çok eğlendik.",
    "Yarın erken kalkmam gerekiyor, o yüzden şimdi yatıyorum.",
    "Bu hafta çok yoğun geçti, biraz dinlenmem lazım.",
    "The meeting started at three and everyone joined on time.",
    "I bought some vegetables and fruit at the market yesterday.",
    "The children are playing in the garden and having fun.",
    "Dinner is ready, so we can sit down now.",
    "We watched a movie last night and really enjoyed it.",
    "I have to wake up early tomorrow, so I am going to bed now.",
    "This week was very busy and I need some rest.",
]


def _question_pool():
    """Short question-like training examples used as distractors."""
    return [(text, label) for text, label in TRAIN_DATA
            if text.rstrip().endswith("?") and len(text) < 60]


def _make_long_example(rng, target, questions, filler_only=False):
    """Wrap ``target`` (text, label) in filler so the text exceeds max_len."""
    if filler_only:
        parts = []
        while sum(len(p) for p in parts) < 110:
            parts.append(rng.choice(STATEMENT_FILLERS))
        return " ".join(parts), 2
    target_text, label = target
    distractor = rng.choice(questions)[0]
    def filler():
        return rng.choice(STATEMENT_FILLERS)

    def _lower_first(sentence):
        return sentence[0].lower() + sentence[1:] if sentence else sentence

    mode = rng.randrange(7)
    if mode == 5:
        # Ask embedded at the end of one long sentence, eval-set style:
        # "... uzun bir açıklama olacak ve ... Ankara mı?"
        base = _lower_first(filler().rstrip("."))
        parts = [f"{base} ve {target_text}"]
    elif mode == 6:
        # Ask first, then a run-on explanation in the same sentence:
        # "Telefonun yok mu bu çok uzun bir cümle ..."
        tail = _lower_first(filler().rstrip("."))
        parts = [f"{target_text} {tail}"]
    elif mode == 0:
        # Filler prefix, question last.
        parts = [filler() for _ in range(rng.randrange(1, 4))]
        parts.append(target_text)
    elif mode == 1:
        # Distractor question early, real question last.
        parts = [distractor, filler(), target_text]
    elif mode == 2:
        # Mixed filler around a distractor, real question last.
        parts = [filler() for _ in range(rng.randrange(1, 3))]
        parts += [distractor, filler(), target_text]
    elif mode == 3:
        # Question first, explanation after ("X mi? Çünkü ...").
        parts = [target_text] + [filler() for _ in range(rng.randrange(2, 5))]
    else:
        # Question embedded in the middle of the text.
        parts = [filler() for _ in range(rng.randrange(1, 3))]
        parts += [target_text] + [filler() for _ in range(rng.randrange(1, 3))]
    text = " ".join(parts)
    # Keep adding filler until the text is comfortably over the chunk limit.
    while len(text) < 110:
        text = f"{rng.choice(STATEMENT_FILLERS)} {text}"
    return text, label


def build_synthetic_dataset(rng, per_class=800):
    """Balanced synthetic long-text examples: (text, label)."""
    by_class = {0: [], 1: [], 2: []}
    for item in TRAIN_DATA:
        by_class[item[1]].append(item)
    questions = _question_pool()

    examples = []
    for cls in (0, 1, 2):
        pool = list(by_class[cls])
        rng.shuffle(pool)
        for target in pool[:per_class]:
            examples.append(_make_long_example(rng, target, questions))
    # Pure-statement long inputs teach the aggregator the unsure class.
    for _ in range(per_class):
        examples.append(_make_long_example(rng, None, questions,
                                           filler_only=True))
    rng.shuffle(examples)
    return examples


@torch.no_grad()
def chunk_features(model, tokenizer, device, text):
    """Per-chunk probability vectors for one long text."""
    pairs = long_input_chunks(text, tokenizer)
    infos = []
    inputs = [model_input for _, model_input in pairs]
    for start in range(0, len(inputs), 64):
        batch = inputs[start:start + 64]
        ids = torch.tensor([tokenizer.encode(t) for t in batch],
                           dtype=torch.long, device=device)
        mask = build_attention_mask(ids, tokenizer.pad_id)
        _, probs = model.predict(ids, mask)
        for row, (_, content) in zip(probs.tolist(),
                                     pairs[start:start + 64]):
            infos.append((row, len(content) or 1))
    return infos


def main():
    parser = argparse.ArgumentParser(
        description="Train the long-input chunk aggregator")
    parser.add_argument("--model", default=MODEL_DIR)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--examples", type=int, default=800,
                        help="Synthetic examples per class")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = resolve_device(args.device)
    model, tokenizer, _ = load_model(args.model, device=device)
    model._aggregator = None  # chunk probs must come from the base LM only

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    examples = build_synthetic_dataset(rng, per_class=args.examples)
    print(f"Synthetic long examples: {len(examples)}")

    features, labels, all_infos = [], [], []
    for i, (text, label) in enumerate(examples):
        infos = chunk_features(model, tokenizer, device, text)
        all_infos.append(infos)
        features.append(build_aggregation_features(infos, NUM_SLOTS,
                                                    NUM_CLASSES))
        labels.append(label)
        if (i + 1) % 400 == 0:
            print(f"  features {i + 1}/{len(examples)}")

    x = torch.stack(features)
    y = torch.tensor(labels, dtype=torch.long)
    # Hold out a slice to compare against the weighted-average fallback.
    n_val = max(1, len(examples) // 10)
    x_val, y_val = x[:n_val], y[:n_val]
    x_train, y_train = x[n_val:], y[n_val:]

    counts = torch.bincount(y_train, minlength=NUM_CLASSES).float()
    weights = counts.sum() / counts.clamp_min(1)
    weights = weights / weights.mean()
    aggregator = ChunkAggregator().to(device)
    optimizer = torch.optim.AdamW(aggregator.parameters(), lr=1e-3,
                                  weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device),
                                    label_smoothing=0.05)
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=256,
                        shuffle=True)
    for epoch in range(1, args.epochs + 1):
        aggregator.train()
        total_loss = 0.0
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(aggregator(xb.to(device)), yb.to(device))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if epoch % 50 == 0 or epoch == 1:
            print(f"epoch {epoch:3d} loss={total_loss / len(loader):.4f}")

    aggregator.eval()
    with torch.no_grad():
        val_preds = aggregator(x_val.to(device)).argmax(dim=-1).cpu()
        val_acc = (val_preds == y_val).float().mean().item()

    # Baseline on the same slice: character-weighted average of chunk probs.
    base_correct = 0
    for infos, label in zip(all_infos[:n_val], y_val.tolist()):
        total = sum(weight for _, weight in infos)
        avg = [sum(p[c] * w for p, w in infos) / total
               for c in range(NUM_CLASSES)]
        if max(range(NUM_CLASSES), key=lambda c: avg[c]) == label:
            base_correct += 1
    base_acc = base_correct / n_val
    print(f"aggregator val accuracy: {val_acc:.4f} (n={n_val})")
    print(f"weighted-average baseline: {base_acc:.4f}")

    out = os.path.join(args.model, "aggregator.pt")
    aggregator.save(out)
    print(f"Saved aggregator to: {out}")


if __name__ == "__main__":
    main()
