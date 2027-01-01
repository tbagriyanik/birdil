"""Training script for the bilingual yes/no/unsure small LM."""

import os
import sys
import time
import argparse

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.dataset import TRAIN_DATA, EVAL_DATA, LABEL_NAMES
from model.small_lm import (CharTokenizer, SmallLM, build_attention_mask,
                            resolve_device, save_model)

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "small_lm")

EPOCHS = 12
BATCH_SIZE = 128
LR = 3e-3
MAX_LEN = 64
SEED = 42
PATIENCE = 4


def set_seed(seed: int):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def encode_dataset(tokenizer: CharTokenizer, data):
    input_ids, labels, masks = [], [], []
    for text, label in data:
        ids = tokenizer.encode(text)
        input_ids.append(ids)
        labels.append(label)
        masks.append(build_attention_mask(torch.tensor(ids), tokenizer.pad_id).tolist())
    return (torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
            torch.tensor(masks, dtype=torch.long))


def accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = logits.argmax(dim=-1)
    return (preds == targets).float().mean().item()


def per_class_metrics(logits: torch.Tensor, targets: torch.Tensor,
                      num_classes: int):
    preds = logits.argmax(dim=-1)
    result = {}
    for cls in range(num_classes):
        tp = int(((preds == cls) & (targets == cls)).sum().item())
        fp = int(((preds == cls) & (targets != cls)).sum().item())
        fn = int(((preds != cls) & (targets == cls)).sum().item())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        result[cls] = {"precision": precision, "recall": recall, "f1": f1,
                       "support": int((targets == cls).sum().item())}
    return result


def main():
    parser = argparse.ArgumentParser(description="Birdil model eğitimi")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="Eğitim cihazı (varsayılan: auto)")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--max-len", type=int, default=MAX_LEN)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.max_len < 8:
        raise ValueError("epochs, batch-size pozitif; max-len en az 8 olmalı.")

    set_seed(SEED)
    device = resolve_device(args.device)
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")

    tokenizer = CharTokenizer(max_len=args.max_len)

    train_ids, train_labels, train_masks = encode_dataset(tokenizer, TRAIN_DATA)
    eval_ids, eval_labels, eval_masks = encode_dataset(tokenizer, EVAL_DATA)

    train_ds = TensorDataset(train_ids, train_masks, train_labels)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        pin_memory=device.type == "cuda",
        num_workers=0,
    )

    model = SmallLM(
        vocab_size=len(tokenizer),
        num_classes=len(LABEL_NAMES),
        d_model=64,
        nhead=4,
        num_layers=3,
        dim_feedforward=128,
        max_len=args.max_len,
        dropout=0.1,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    # Class imbalance is real in the curated data; weighted loss protects the
    # smaller unsure class without throwing away examples.
    counts = torch.bincount(train_labels, minlength=len(LABEL_NAMES)).float()
    class_weights = (counts.sum() / counts.clamp_min(1))
    class_weights = class_weights / class_weights.mean()
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    num_classes = len(LABEL_NAMES)
    best_eval_acc = 0.0
    best_eval_loss = float("inf")
    stale_epochs = 0

    print(f"Train samples: {len(TRAIN_DATA)} | Eval samples: {len(EVAL_DATA)}")
    print(f"Vocab size: {len(tokenizer)} | Classes: {LABEL_NAMES}\n")

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        train_acc = 0.0
        n_batches = 0

        for batch_ids, batch_mask, batch_labels in train_loader:
            batch_ids = batch_ids.to(device)
            batch_mask = batch_mask.to(device)
            batch_labels = batch_labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16,
                                enabled=device.type == "cuda"):
                logits = model(batch_ids, batch_mask)
                loss = criterion(logits, batch_labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()
            train_acc += accuracy(logits, batch_labels)
            n_batches += 1

        train_loss /= n_batches
        train_acc /= n_batches

        # Evaluation
        model.eval()
        with torch.no_grad():
            eval_logits = model(eval_ids.to(device), eval_masks.to(device))
            eval_loss = criterion(eval_logits, eval_labels.to(device)).item()
            eval_acc = accuracy(eval_logits, eval_labels.to(device))
            metrics = per_class_metrics(eval_logits, eval_labels.to(device),
                                        num_classes)

        improved = eval_acc > best_eval_acc or (eval_acc == best_eval_acc and eval_loss < best_eval_loss)
        if improved:
            best_eval_acc = eval_acc
            best_eval_loss = eval_loss
            stale_epochs = 0
            save_model(model, tokenizer, LABEL_NAMES, MODEL_DIR)
            tag = " <-- BEST"
        else:
            tag = ""
            stale_epochs += 1

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"eval_loss={eval_loss:.4f} eval_acc={eval_acc:.4f}{tag}"
        )

        if epoch % 10 == 0 or improved:
            print("  Per-class (precision/recall/f1/support):")
            for cls in range(num_classes):
                m = metrics[cls]
                name = LABEL_NAMES[cls]
                print(
                    f"    {name:14s} p={m['precision']:.2f} "
                    f"r={m['recall']:.2f} f1={m['f1']:.2f} "
                    f"n={m['support']}"
                )

        if stale_epochs >= args.patience:
            print(f"Early stopping: {args.patience} epoch boyunca iyileşme yok.")
            break

    print(f"\nBest eval accuracy: {best_eval_acc:.4f}")
    print(f"Model saved to: {MODEL_DIR}")


if __name__ == "__main__":
    main()
