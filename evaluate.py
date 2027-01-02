"""Evaluate the trained LM on curated, template-disjoint sets."""

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from data.eval_sets import get_eval_sets  # noqa: E402
from model.predict import predict_text  # noqa: E402
from model.small_lm import load_model  # noqa: E402
from model.versioning import git_revision, read_version, reports_dir  # noqa: E402

from core.reports import eval_report_markdown, write_report  # noqa: E402

RUNS_DIR = os.path.join(ROOT, "runs")

LABELS = {0: "evet/yes", 1: "hayır/no", 2: "bilmiyorum/unsure"}
CLASSES = (0, 1, 2)


def predict(text, model, tokenizer, device):
    label, probs, _, _ = predict_text(text, model, tokenizer, device)
    return label, probs


def confusion_matrix(pairs):
    matrix = [[0] * 3 for _ in range(3)]
    for true, pred in pairs:
        matrix[true][pred] += 1
    return matrix


def per_class_metrics(pairs):
    matrix = confusion_matrix(pairs)
    metrics = {}
    for cls in CLASSES:
        tp = matrix[cls][cls]
        fp = sum(matrix[other][cls] for other in CLASSES if other != cls)
        fn = sum(matrix[cls][other] for other in CLASSES if other != cls)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        metrics[cls] = {
            "precision": precision, "recall": recall, "f1": f1,
            "support": tp + fn,
        }
    return metrics, matrix


def calibration(probs, true_labels, bins=15):
    if not probs:
        return 0.0, 0.0
    brier = 0.0
    for probabilities, true in zip(probs, true_labels):
        one_hot = [0.0, 0.0, 0.0]
        one_hot[true] = 1.0
        brier += sum((probabilities[i] - one_hot[i]) ** 2 for i in range(3))
    brier /= len(probs)

    buckets = [[] for _ in range(bins)]
    for probabilities, true in zip(probs, true_labels):
        confidence = max(probabilities)
        index = min(int(confidence * bins), bins - 1)
        buckets[index].append((confidence, true, probabilities))

    ece = 0.0
    for bucket in buckets:
        if not bucket:
            continue
        accuracy = sum(1 for _, true, probabilities in bucket
                       if max(range(3), key=lambda i: probabilities[i]) == true
                       ) / len(bucket)
        avg_confidence = sum(item[0] for item in bucket) / len(bucket)
        ece += (len(bucket) / len(probs)) * abs(accuracy - avg_confidence)
    return ece, brier


def categorize_error(text, expected, predicted, note=""):
    """Classify using observable error evidence, not a single keyword."""
    low_text = (text or "").lower()
    low_note = (note or "").lower()
    negation_markers = re.findall(
        r"\b(?:değil|degil|yok|not|never|hiç|hic|olamaz)\b|n't", low_text)
    if "negation" in low_note and negation_markers:
        return "negation"
    if expected == "bilmiyorum/unsure" and predicted in ("evet/yes", "hayır/no"):
        return "open_ended_to_yn"
    if expected in ("evet/yes", "hayır/no") and predicted == "bilmiyorum/unsure":
        return "yn_to_unsure"
    if "factual" in low_note or (
        expected in ("evet/yes", "hayır/no") and predicted in ("evet/yes", "hayır/no")
    ):
        return "factual_confusion"
    if "long" in low_note or len(text or "") > 64:
        return "long_text"
    if any(tok in low_note for tok in ("typo", "slang", "colloquial", "user")):
        return "typo_or_slang"
    return "other"


def error_evidence(text, expected, predicted, note=""):
    """Return auditable signals used by the heuristic categorizer."""
    low_text = (text or "").lower()
    return {
        "has_negation_marker": bool(re.search(
            r"\b(?:değil|degil|yok|not|never|hiç|hic|olamaz)\b|n't", low_text)),
        "is_long": len(text or "") > 64 or "long" in (note or "").lower(),
        "has_user_noise": any(token in (note or "").lower()
                               for token in ("typo", "slang", "colloquial", "user")),
        "expected": expected,
        "predicted": predicted,
    }


def evaluate_set(rows, model, tokenizer, device):
    pairs = []
    errors = []
    error_categories = {}
    all_probs = []
    for text, expected, note in rows:
        pred, probs = predict(text, model, tokenizer, device)
        pairs.append((expected, pred))
        all_probs.append(probs)
        if pred != expected:
            category = categorize_error(text, LABELS[expected], LABELS[pred], note)
            error_categories[category] = error_categories.get(category, 0) + 1
            errors.append({
                "text": text,
                "expected": LABELS[expected],
                "predicted": LABELS[pred],
                "probs": probs,
                "note": note,
                "category": category,
                "category_evidence": error_evidence(
                    text, LABELS[expected], LABELS[pred], note),
            })
    metrics, matrix = per_class_metrics(pairs)
    ece, brier = calibration(all_probs, [pair[0] for pair in pairs])
    accuracy = sum(1 for true, pred in pairs if true == pred) / len(pairs)
    return {
        "n": len(pairs),
        "accuracy": accuracy,
        "macro_f1": sum(metrics[cls]["f1"] for cls in CLASSES) / len(CLASSES),
        "per_class": metrics,
        "confusion": matrix,
        "ece": ece,
        "brier": brier,
        "error_categories": error_categories,
        "errors": errors,
    }


def print_report(results):
    print(f"{'set':14s} {'n':>4s} {'acc':>6s} {'macroF1':>8s} {'ece':>6s} {'brier':>7s}")
    print("-" * 48)
    for name, result in results.items():
        print(f"{name:14s} {result['n']:4d} {result['accuracy']:6.3f} "
              f"{result['macro_f1']:8.3f} {result['ece']:6.3f} {result['brier']:7.3f}")
    print()
    for name, result in results.items():
        print(f"[{name}] per-class:")
        for cls in CLASSES:
            metric = result["per_class"][cls]
            print(f"  {LABELS[cls]:22s} n={metric['support']:3d} "
                  f"p={metric['precision']:.3f} r={metric['recall']:.3f} "
                  f"f1={metric['f1']:.3f}")
        print(f"  confusion (rows=true, cols=pred): {result['confusion']}")
        cats = result.get("error_categories") or {}
        if cats:
            summary = ", ".join(f"{k}={v}" for k, v in sorted(cats.items(), key=lambda x: -x[1]))
            print(f"  error categories: {summary}")
    total = sum(result["n"] for result in results.values())
    correct = sum(result["n"] - len(result["errors"]) for result in results.values())
    print(f"\noverall: {correct}/{total} = {correct / total:.3f}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate the birdil LM")
    parser.add_argument("--model", default=os.path.join(ROOT, "runs", "small_lm"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--set", dest="selected", action="append",
                        help="Evaluate one set (repeatable); default all")
    parser.add_argument("--json", dest="json_path", default="")
    parser.add_argument("--md", dest="md_path", default="",
                        help="Write a Markdown report to this path")
    parser.add_argument("--report", action="store_true",
                        help="Write JSON+Markdown reports to runs/reports/")
    parser.add_argument("--fail-under", type=float, default=0.0)
    args = parser.parse_args()

    sets = get_eval_sets()
    selected = args.selected or list(sets)
    missing = [name for name in selected if name not in sets]
    if missing:
        raise SystemExit(f"Unknown set(s): {', '.join(missing)}")

    model, tokenizer, _ = load_model(args.model, device=args.device)
    results = {name: evaluate_set(sets[name], model, tokenizer, args.device)
               for name in selected}

    print_report(results)
    for name, result in results.items():
        if result["errors"]:
            print(f"\n{name} errors ({len(result['errors'])}):")
            for error in result["errors"][:20]:
                print(f"  {error['text']!r} expected={error['expected']} "
                      f"got={error['predicted']} note={error['note']!r}")
            remaining = len(result["errors"]) - 20
            if remaining > 0:
                print(f"  ... and {remaining} more")

    version_info = read_version(args.model)
    model_version = version_info.get("version", "")
    report = {
        "kind": "eval",
        "version": model_version,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git_revision(),
        "model_dir": os.path.abspath(args.model),
        "model_version": model_version,
        "device": args.device,
        "sets": selected,
        "results": {
            name: {key: value for key, value in result.items()
                   if key != "errors"}
            for name, result in results.items()
        },
        "errors": {name: result["errors"] for name, result in results.items()},
    }

    if args.json_path:
        payload = {
            name: {key: value for key, value in result.items() if key != "errors"}
            for name, result in results.items()
        }
        payload["errors"] = {name: result["errors"] for name, result in results.items()}
        path = os.path.abspath(args.json_path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        print(f"\nJSON report: {path}")

    if args.md_path or args.report:
        markdown = eval_report_markdown(report)
        if args.md_path:
            md_path = os.path.abspath(args.md_path)
            os.makedirs(os.path.dirname(md_path), exist_ok=True)
            with open(md_path, "w", encoding="utf-8") as handle:
                handle.write(markdown)
            print(f"\nMarkdown report: {md_path}")
        if args.report:
            json_path, md_path = write_report(
                reports_dir(RUNS_DIR), "eval", report, markdown)
            print(f"Eval report: {md_path}")
            print(f"            {json_path}")

    if args.fail_under > 0:
        total = sum(result["n"] for result in results.values())
        correct = sum(result["n"] - len(result["errors"]) for result in results.values())
        accuracy = correct / total if total else 0.0
        if accuracy < args.fail_under:
            raise SystemExit(f"Accuracy {accuracy:.3f} below {args.fail_under:.3f}")


if __name__ == "__main__":
    main()
