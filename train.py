"""Training script for the bilingual yes/no/unsure small LM."""

import math
import os
import sys
import argparse
from datetime import datetime, timezone

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.dataset import (TRAIN_DATA, VALIDATION_DATA, CALIBRATION_DATA,
                          TEST_DATA, LABEL_NAMES)
from model.small_lm import (CharTokenizer, SmallLM, build_attention_mask,
                            load_model, resolve_device, save_model)
from model.calibration import (DEFAULT_MIN_COVERAGE,
                               DEFAULT_TARGET_ANSWERED_ACCURACY, brier_score,
                               choose_threshold, expected_calibration_error,
                               fit_temperature, nll_score, save_calibration,
                               threshold_stats)
from model.versioning import (archive_model, git_revision, new_version,
                              reports_dir, versions_dir, write_version)

from core.reports import train_report_markdown, write_report

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
RUNS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")
MODEL_DIR = os.path.join(RUNS_DIR, "small_lm")

EPOCHS = 30
BATCH_SIZE = 128
LR = 1.5e-3
MAX_LEN = 64
SEED = 42
PATIENCE = 8
WARMUP_RATIO = 0.1
LABEL_SMOOTHING = 0.05
EVAL_CHUNK = 256

# Release gates are intentionally per evaluation set.  Overall accuracy can
# hide a regression in the user-facing or long-context paths.
EVAL_MIN_ACCURACY = {
    "realistic": 0.80,
    "adversarial": 0.80,
    "long": 0.75,
    "long_real": 0.75,
    "user_curated": 0.80,
    "user_synthetic": 0.80,
}

# Model capacity. Keep it moderate: the dataset is a few thousand short
# examples, so anything much larger overfits on CPU.
MODEL_CFG = {
    "d_model": 128,
    "nhead": 8,
    "num_layers": 4,
    "dim_feedforward": 256,
    "dropout": 0.15,
    "pooling": "cls+mean",
}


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


def build_lr_lambda(warmup_steps: int, total_steps: int, base_lr: float):
    """Linear warmup followed by cosine decay, expressed in per-step multipliers."""
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            # Avoid a zero lr at the very first step.
            return max((step + 1) / max(1, warmup_steps), 0.1)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress))
    return lr_lambda


def main():
    parser = argparse.ArgumentParser(description="birdil model eğitimi")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda",
                        help="Eğitim cihazı (varsayılan: cuda, GPU yoksa --device cpu kullanın)")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--max-len", type=int, default=MAX_LEN)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--d-model", type=int, default=MODEL_CFG["d_model"])
    parser.add_argument("--nhead", type=int, default=MODEL_CFG["nhead"])
    parser.add_argument("--num-layers", type=int, default=MODEL_CFG["num_layers"])
    parser.add_argument("--dim-feedforward", type=int,
                        default=MODEL_CFG["dim_feedforward"])
    parser.add_argument("--dropout", type=float, default=MODEL_CFG["dropout"])
    parser.add_argument("--seed", type=int, default=SEED,
                        help="Rastgelelik tohumu (tekrarlanabilirlik için)")
    parser.add_argument("--model-dir", default=MODEL_DIR,
                        help="Model output directory (default: runs/small_lm)")
    parser.add_argument("--archive", action="store_true",
                        help="Snapshot artifacts into runs/versions/<version>/")
    parser.add_argument("--version", default="",
                        help="Version id for version.json/reports (default: timestamped)")
    parser.add_argument("--skip-eval", action="store_true",
                        help="Skip automatic post-training evaluation on all eval sets")
    parser.add_argument("--compare-with", default="",
                        help="Previous model dir to compare against; blocks archiving on accuracy regression")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.max_len < 8:
        raise ValueError("epochs, batch-size pozitif; max-len en az 8 olmalı.")
    if args.nhead < 1:
        raise ValueError("nhead en az 1 olmalı.")

    set_seed(args.seed)
    device = resolve_device(args.device)
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")

    tokenizer = CharTokenizer(max_len=args.max_len)

    train_ids, train_labels, train_masks = encode_dataset(tokenizer, TRAIN_DATA)
    val_ids, val_labels, val_masks = encode_dataset(tokenizer, VALIDATION_DATA)
    cal_ids, cal_labels, cal_masks = encode_dataset(tokenizer, CALIBRATION_DATA)
    test_ids, test_labels, test_masks = encode_dataset(tokenizer, TEST_DATA)

    train_ds = TensorDataset(train_ids, train_masks, train_labels)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        pin_memory=device.type == "cuda",
        num_workers=0,
    )

    model = SmallLM(
        vocab_size=len(tokenizer),
        num_classes=len(LABEL_NAMES),
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        max_len=args.max_len,
        dropout=args.dropout,
        pooling=MODEL_CFG["pooling"],
    ).to(device)

    decay_params, non_decay_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.endswith("bias") or "norm" in name:
            non_decay_params.append(param)
        else:
            decay_params.append(param)
    optimizer = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": 0.01},
         {"params": non_decay_params, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.98), eps=1e-8,
    )

    # Class imbalance is real in the curated data; weighted loss protects the
    # smaller unsure class without throwing away examples.
    counts = torch.bincount(train_labels, minlength=len(LABEL_NAMES)).float()
    class_weights = (counts.sum() / counts.clamp_min(1))
    class_weights = class_weights / class_weights.mean()
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device),
                                   label_smoothing=LABEL_SMOOTHING)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    steps_per_epoch = max(1, len(train_loader))
    warmup_steps = max(1, int(steps_per_epoch * args.epochs * WARMUP_RATIO))
    total_steps = steps_per_epoch * args.epochs
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, build_lr_lambda(warmup_steps, total_steps, args.lr))

    num_classes = len(LABEL_NAMES)
    best_val_acc = 0.0
    best_val_loss = float("inf")
    stale_epochs = 0
    epoch_history = []
    stopped_early = False

    print(
        f"Train samples: {len(TRAIN_DATA)} | Validation samples: {len(VALIDATION_DATA)} | "
        f"Calibration samples: {len(CALIBRATION_DATA)} | Test samples: {len(TEST_DATA)}"
    )
    print(f"Vocab size: {len(tokenizer)} | Classes: {LABEL_NAMES}")
    print(f"Model params: {sum(p.numel() for p in model.parameters()):,} "
          f"(d_model={args.d_model}, layers={args.num_layers}, "
          f"ff={args.dim_feedforward}, heads={args.nhead})\n")
    global_step = 0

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
            if not torch.isfinite(loss):
                print(f"Uyarı: adım {global_step} için sonlu olmayan kayıp atlandı ({loss.item()}).")
                optimizer.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()
            train_acc += accuracy(logits, batch_labels)
            n_batches += 1
            scheduler.step()
            global_step += 1

        train_loss /= n_batches
        train_acc /= n_batches

        # Validation in chunks so a bigger model does not allocate a huge
        # activation tensor in one go. Validation drives early stopping and
        # model selection; it is never used for calibration.
        model.eval()
        with torch.no_grad():
            val_logits_parts = []
            for i in range(0, len(val_ids), EVAL_CHUNK):
                part_logits = model(val_ids[i:i + EVAL_CHUNK].to(device),
                                    val_masks[i:i + EVAL_CHUNK].to(device))
                val_logits_parts.append(part_logits.float())
            val_logits = torch.cat(val_logits_parts, dim=0)
            val_labels_dev = val_labels.to(device)
            val_loss = criterion(val_logits, val_labels_dev).item()
            val_acc = accuracy(val_logits, val_labels_dev)
            metrics = per_class_metrics(val_logits, val_labels_dev, num_classes)

        improved = val_acc > best_val_acc or (val_acc == best_val_acc and val_loss < best_val_loss)
        if improved:
            best_val_acc = val_acc
            best_val_loss = val_loss
            stale_epochs = 0
            save_model(model, tokenizer, LABEL_NAMES, args.model_dir)
            tag = " <-- BEST"
        else:
            tag = ""
            stale_epochs += 1

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
            f" lr={optimizer.param_groups[0]['lr']:.2e}{tag}"
        )

        epoch_history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "lr": optimizer.param_groups[0]["lr"],
            "best": bool(improved),
        })

        if epoch % 5 == 0 or improved:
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
            stopped_early = True
            break

    # Post-training calibration on the held-out calibration split: fit a
    # temperature for the probabilities and pick the confidence cutoff that
    # routes low-confidence predictions to the unsure class. The calibration
    # split is disjoint from the validation split used for model selection, so
    # the fitted temperature and threshold are not biased by selection. The
    # best checkpoint on disk is reloaded so calibration matches what
    # inference will actually use.
    calibration_report = None
    if os.path.isfile(os.path.join(args.model_dir, "model.pt")):
        try:
            cal_model, _, _ = load_model(args.model_dir, device=str(device))
            with torch.no_grad():
                logits_parts = []
                for i in range(0, len(cal_ids), EVAL_CHUNK):
                    logits_parts.append(cal_model(
                        cal_ids[i:i + EVAL_CHUNK].to(device),
                        cal_masks[i:i + EVAL_CHUNK].to(device)).float())
                cal_logits = torch.cat(logits_parts, dim=0)
            cal_labels = cal_labels.to(device)
            temperature = fit_temperature(cal_logits, cal_labels)
            raw_probs = cal_logits.softmax(dim=-1)
            cal_probs = (cal_logits / temperature).softmax(dim=-1)
            threshold, threshold_acc = choose_threshold(
                cal_probs, cal_labels,
                target_answered_accuracy=DEFAULT_TARGET_ANSWERED_ACCURACY,
                min_coverage=DEFAULT_MIN_COVERAGE)
            stats = threshold_stats(cal_probs, cal_labels, threshold)
            metrics = {
                "n": len(CALIBRATION_DATA),
                "split": "train.py calibration split",
                "ece_raw": expected_calibration_error(raw_probs, cal_labels),
                "ece_calibrated": expected_calibration_error(cal_probs, cal_labels),
                "brier_raw": brier_score(raw_probs, cal_labels),
                "brier_calibrated": brier_score(cal_probs, cal_labels),
                "nll_raw": nll_score(cal_logits, cal_labels),
                "nll_calibrated": nll_score(cal_logits, cal_labels, temperature),
                "threshold_accuracy": threshold_acc,
                "threshold_coverage": stats["coverage"],
                "threshold_answered_accuracy": stats["answered_accuracy"],
                "target_answered_accuracy": DEFAULT_TARGET_ANSWERED_ACCURACY,
                "temperature": temperature,
                "min_confidence": threshold,
            }
            save_calibration(args.model_dir, temperature, threshold, metrics)
            calibration_report = metrics
            print(f"\nCalibration (calibration n={len(CALIBRATION_DATA)}):")
            print(f"  temperature={temperature:.3f}  "
                  f"min_confidence={threshold:.2f} (acc={threshold_acc:.4f}, "
                  f"coverage={stats['coverage']:.3f}, "
                  f"answered_acc={stats['answered_accuracy']:.3f})")
            print(f"  ECE {metrics['ece_raw']:.4f} -> {metrics['ece_calibrated']:.4f} | "
                  f"Brier {metrics['brier_raw']:.4f} -> {metrics['brier_calibrated']:.4f} | "
                  f"NLL {metrics['nll_raw']:.4f} -> {metrics['nll_calibrated']:.4f}")
            print(f"  Saved: {os.path.join(args.model_dir, 'calibration.json')}")
        except Exception as exc:
            print(f"Calibration skipped: {exc}")

    # Held-out test set: reported only, never used for model selection,
    # calibration, or early stopping.
    test_report = None
    if os.path.isfile(os.path.join(args.model_dir, "model.pt")):
        try:
            test_model, _, _ = load_model(args.model_dir, device=str(device))
            with torch.no_grad():
                logits_parts = []
                for i in range(0, len(test_ids), EVAL_CHUNK):
                    logits_parts.append(test_model(
                        test_ids[i:i + EVAL_CHUNK].to(device),
                        test_masks[i:i + EVAL_CHUNK].to(device)).float())
                test_logits = torch.cat(logits_parts, dim=0)
            test_labels_dev = test_labels.to(device)
            test_loss = criterion(test_logits, test_labels_dev).item()
            test_acc = accuracy(test_logits, test_labels_dev)
            test_probs = (test_logits / max(calibration_report.get("temperature", 1.0) if calibration_report else 1.0, 1e-3)).softmax(dim=-1) if calibration_report else test_logits.softmax(dim=-1)
            temperature = (calibration_report or {}).get("temperature", 1.0)
            test_probs = (test_logits / max(temperature, 1e-3)).softmax(dim=-1)
            test_report = {
                "n": len(TEST_DATA),
                "split": "train.py held-out test",
                "loss": test_loss,
                "accuracy": test_acc,
                "ece": expected_calibration_error(test_probs, test_labels_dev),
                "brier": brier_score(test_probs, test_labels_dev),
            }
            print(f"\nTest (held-out n={len(TEST_DATA)}): "
                  f"loss={test_loss:.4f} acc={test_acc:.4f} "
                  f"ECE={test_report['ece']:.4f} Brier={test_report['brier']:.4f}")
        except Exception as exc:
            print(f"Test evaluation skipped: {exc}")

    # Versioning + reports: every run leaves a version.json next to the
    # artifacts and a JSON/Markdown report under runs/reports/.
    version = args.version or new_version()
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    version_info = {
        "version": version,
        "kind": "small_lm",
        "created_at": created_at,
        "git": git_revision(),
        "device": str(device),
        "torch": torch.__version__,
        "python": sys.version.split()[0],
        "args": vars(args),
        "data": {
            "train": len(TRAIN_DATA),
            "validation": len(VALIDATION_DATA),
            "calibration": len(CALIBRATION_DATA),
            "test": len(TEST_DATA),
            "vocab": len(tokenizer),
            "classes": LABEL_NAMES,
        },
        "model": {
            "num_params": sum(p.numel() for p in model.parameters()),
            "d_model": args.d_model,
            "nhead": args.nhead,
            "num_layers": args.num_layers,
            "dim_feedforward": args.dim_feedforward,
            "max_len": args.max_len,
            "pooling": MODEL_CFG["pooling"],
        },
        "best_val_acc": best_val_acc,
        "best_val_loss": best_val_loss,
        "epochs_run": len(epoch_history),
        "stopped_early": stopped_early,
        "history": epoch_history,
        "calibration": calibration_report,
        "test": test_report,
    }
    eval_summary = None
    regressed = False
    eval_failed = False
    comparison_required = bool(args.compare_with)
    if not args.skip_eval and os.path.isfile(os.path.join(args.model_dir, "model.pt")):
        try:
            from data.eval_sets import get_eval_sets
            from evaluate import evaluate_set

            eval_sets = get_eval_sets()
            eval_model, eval_tok, _ = load_model(args.model_dir, device=str(device))
            new_results = {
                name: evaluate_set(rows, eval_model, eval_tok, str(device))
                for name, rows in eval_sets.items()
            }
            new_total = sum(r["n"] for r in new_results.values())
            new_correct = sum(r["n"] - len(r["errors"]) for r in new_results.values())
            new_overall = new_correct / new_total if new_total else 0.0
            eval_summary = {
                "overall_accuracy": new_overall,
                "sets": {
                    name: {
                        "n": r["n"],
                        "accuracy": r["accuracy"],
                        "macro_f1": r["macro_f1"],
                        "error_categories": r.get("error_categories", {}),
                    }
                    for name, r in new_results.items()
                },
            }
            print(f"\nPost-training eval (all sets): overall={new_overall:.3f} ({new_correct}/{new_total})")

            gate_failures = {
                name: {"accuracy": result["accuracy"], "minimum": EVAL_MIN_ACCURACY[name]}
                for name, result in new_results.items()
                if result["accuracy"] < EVAL_MIN_ACCURACY.get(name, 0.0)
            }
            eval_summary["acceptance"] = {
                "minimum_accuracy": EVAL_MIN_ACCURACY,
                "failures": gate_failures,
                "passed": not gate_failures,
            }
            if gate_failures:
                regressed = True
                print(f"Per-set acceptance failed: {gate_failures}")

            if comparison_required:
                if not os.path.isfile(os.path.join(args.compare_with, "model.pt")):
                    raise FileNotFoundError(
                        f"Comparison model not found: {args.compare_with}")
                prev_model, prev_tok, _ = load_model(args.compare_with, device=str(device))
                prev_results = {
                    name: evaluate_set(rows, prev_model, prev_tok, str(device))
                    for name, rows in eval_sets.items()
                }
                prev_total = sum(r["n"] for r in prev_results.values())
                prev_correct = sum(r["n"] - len(r["errors"]) for r in prev_results.values())
                prev_overall = prev_correct / prev_total if prev_total else 0.0
                delta = new_overall - prev_overall
                set_deltas = {
                    name: new_results[name]["accuracy"] - prev_results[name]["accuracy"]
                    for name in eval_sets
                }
                regressed_sets = {
                    name: value for name, value in set_deltas.items() if value < 0.0
                }
                eval_summary["comparison"] = {
                    "previous_model_dir": os.path.abspath(args.compare_with),
                    "previous_overall_accuracy": prev_overall,
                    "delta": delta,
                    "set_deltas": set_deltas,
                    "regressed_sets": regressed_sets,
                    "regressed": bool(regressed_sets),
                }
                print(
                    f"Model comparison vs {args.compare_with}: "
                    f"prev={prev_overall:.3f} new={new_overall:.3f} delta={delta:+.3f}"
                )
                if regressed_sets:
                    regressed = True
                    print(f"Per-set accuracy regressed; refusing to publish/archive: {regressed_sets}")
        except Exception as exc:
            eval_failed = True
            regressed = True
            print(f"Post-training evaluation FAILED: {exc}")
    else:
        # An archive without a completed evaluation is not a publishable
        # artifact, including an explicit --skip-eval invocation.
        eval_failed = True
        regressed = True
        print("Post-training evaluation FAILED: evaluation was skipped or model.pt is missing.")

    if comparison_required and not eval_summary:
        eval_failed = True
        regressed = True
        print("Post-training evaluation FAILED: requested model comparison did not complete.")

    version_info["eval"] = eval_summary
    try:
        write_version(args.model_dir, version_info)
    except OSError as exc:
        print(f"Version metadata skipped: {exc}")

    report = dict(version_info)
    report["report_kind"] = "train"
    try:
        json_path, md_path = write_report(
            reports_dir(RUNS_DIR), "train", report,
            train_report_markdown(report), file_version="")
        print(f"Train report: {md_path}")
        print(f"              {json_path}")
    except OSError as exc:
        print(f"Report skipped: {exc}")

    if args.archive:
        if eval_failed:
            print("Archive blocked: evaluation did not complete successfully.")
        elif regressed:
            print("Archive blocked: release acceptance/comparison gate failed.")
        else:
            try:
                target = archive_model(args.model_dir, versions_dir(RUNS_DIR),
                                       version=version)
                print(f"Archived to: {target}")
            except OSError as exc:
                print(f"Archive skipped: {exc}")

    print(f"\nBest validation accuracy: {best_val_acc:.4f}")
    print(f"Model saved to: {args.model_dir} (version {version})")
    if eval_failed or regressed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
