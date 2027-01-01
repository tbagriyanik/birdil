#!/usr/bin/env python
"""End-to-end evaluation for the BirdiL pipeline and raw checkpoint.

Compares:
  * the full pipeline (with long-question extraction) against the same pipeline
    with extraction disabled, isolating the extraction gain;
  * the raw LM on the full text and on the extracted question, so model errors
    are not confused with pipeline math/uncertainty handling;
  * math items separately from non-math items.

The held-out TEST_DATA rows are pinned by ``tests/frozen_test_manifest.json``
by default. Run ``python tools/make_frozen_manifest.py`` only after a deliberate
dataset-split change.
"""

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.context import ConversationContext  # noqa: E402
from core.pipeline import Predictor  # noqa: E402
from data.dataset import TEST_DATA  # noqa: E402
from data.eval_sets import get_eval_sets  # noqa: E402
from model.predict import extract_primary_question, predict_text  # noqa: E402
from model.small_lm import load_model  # noqa: E402
from model.versioning import git_revision, read_version, report_paths  # noqa: E402

LABELS = (0, 1, 2)
LABEL_NAMES = {0: "evet/yes", 1: "hayır/no", 2: "bilmiyorum/unsure"}
MANIFEST_PATH = os.path.join(ROOT, "tests", "frozen_test_manifest.json")


def canonical_rows(rows):
    return [[str(row[0]), int(row[1])] for row in rows]


def manifest_hash(rows):
    import hashlib
    payload = json.dumps(canonical_rows(rows), ensure_ascii=False,
                         sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def verify_frozen_manifest(path=MANIFEST_PATH, rows=None):
    """Return (ok, message). The manifest must pin TEST_DATA exactly."""
    rows = TEST_DATA if rows is None else rows
    try:
        with open(path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"cannot read frozen manifest {path}: {exc}"
    actual_rows = canonical_rows(rows)
    if manifest.get("rows") != actual_rows:
        return False, (f"frozen manifest {path} rows differ from TEST_DATA "
                       f"({len(manifest.get('rows', []))} vs {len(actual_rows)}); "
                       "run python tools/make_frozen_manifest.py after a deliberate split change")
    expected = manifest.get("sha256")
    actual = manifest_hash(rows)
    if expected != actual:
        return False, f"frozen manifest sha256 {expected} != current {actual}"
    return True, f"ok ({len(actual_rows)} rows, sha256={actual})"


def _metrics_from_pairs(pairs):
    """pairs: iterable of (text, label, predicted, probs, is_math)."""
    total = 0
    correct = 0
    confusion = Counter()
    per_label = {label: {"support": 0, "correct": 0} for label in LABELS}
    confidence_bins = defaultdict(list)
    for _text, label, predicted, probs, _is_math in pairs:
        total += 1
        correct += int(predicted == label)
        confusion[(label, predicted)] += 1
        per_label[label]["support"] += 1
        per_label[label]["correct"] += int(predicted == label)
        confidence = float(probs[predicted]) if probs else 0.0
        confidence_bins[min(9, max(0, int(confidence * 10)))].append(
            (float(probs[label]) if probs else 0.0, int(predicted == label)))

    f1_scores = []
    for label in LABELS:
        support = per_label[label]["support"]
        if not support:
            f1_scores.append(0.0)
            continue
        tp = per_label[label]["correct"]
        fp = sum(c for (a, b), c in confusion.items() if b == label and a != label)
        fn = sum(c for (a, b), c in confusion.items() if a == label and b != label)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) else 0.0)
        f1_scores.append(f1)

    ece_num = 0.0
    for bucket in confidence_bins.values():
        if not bucket:
            continue
        avg_conf = sum(item[0] for item in bucket) / len(bucket)
        acc = sum(item[1] for item in bucket) / len(bucket)
        ece_num += (len(bucket) / total) * abs(acc - avg_conf)
    return {
        "n": total,
        "accuracy": correct / total if total else 0.0,
        "macro_f1": sum(f1_scores) / len(f1_scores) if f1_scores else 0.0,
        "ece": ece_num,
        "confusion": {f"{a}->{b}": c for (a, b), c in sorted(confusion.items())},
        "per_class": {
            LABEL_NAMES[label]: {
                "support": per_label[label]["support"],
                "correct": per_label[label]["correct"],
            }
            for label in LABELS
        },
    }


def _pipeline_result_math(result):
    return bool(result.get("math") or result.get("math_result"))


def evaluate_pipeline_rows(predictor, rows, settings, use_extraction=True):
    import core.pipeline as pipeline_module

    original = pipeline_module.extract_primary_question
    if not use_extraction:
        pipeline_module.extract_primary_question = lambda text, min_chars=60: None
    pairs = []
    try:
        for text, label, *_extra in rows:
            context = ConversationContext(max_memory=settings.get("max_memory", 10))
            result = predictor.predict(text, settings, context=context)
            probs = [item["prob"] for item in result.get("probs", [])]
            pairs.append((text, label, result["label_id"], probs,
                          _pipeline_result_math(result)))
    finally:
        pipeline_module.extract_primary_question = original
    metrics = _metrics_from_pairs(pairs)
    metrics["math"] = {
        "n": sum(1 for pair in pairs if pair[4]),
        "accuracy": None,
    }
    math_pairs = [pair for pair in pairs if pair[4]]
    non_math_pairs = [pair for pair in pairs if not pair[4]]
    metrics["math"]["accuracy"] = (
        sum(int(pair[2] == pair[1]) for pair in math_pairs) / len(math_pairs)
        if math_pairs else None)
    metrics["non_math"] = _metrics_from_pairs(non_math_pairs)
    metrics["non_math"]["math"] = {"n": 0, "accuracy": None}
    return metrics, pairs


def evaluate_raw_rows(model, tokenizer, device, rows, settings, use_extraction=True):
    pairs = []
    threshold = float(settings.get("min_confidence", 0.0))
    for text, label, *_extra in rows:
        candidate = text
        if use_extraction:
            candidate = extract_primary_question(text) or text
        _label, probs, _tokens, _chunked = predict_text(
            candidate, model, tokenizer, device)
        confidence = float(probs[_label])
        predicted = 2 if confidence < threshold else _label
        pairs.append((text, label, predicted, [float(p) for p in probs], False))
    return _metrics_from_pairs(pairs)


def _weighted(pairs):
    total = sum(pair["n"] for pair in pairs)
    correct = sum(pair["accuracy"] * pair["n"] for pair in pairs)
    return correct / total if total else 0.0


def evaluate_checkpoint(checkpoint, settings, set_names, device="cpu",
                        use_extraction=True, verify_manifest=True):
    model, tokenizer, label_names = load_model(checkpoint, device=device)
    predictor = Predictor(model, tokenizer, device, label_names)
    all_sets = get_eval_sets()
    all_sets["test"] = TEST_DATA
    rows_by_set = {name: all_sets[name] for name in set_names if name in all_sets}
    missing = [name for name in set_names if name not in all_sets]
    if missing:
        raise KeyError(f"unknown eval set(s): {', '.join(missing)}")

    manifest_ok = True
    manifest_message = "skipped"
    if verify_manifest and "test" in rows_by_set:
        manifest_ok, manifest_message = verify_frozen_manifest(MANIFEST_PATH, TEST_DATA)
        if not manifest_ok:
            raise RuntimeError(manifest_message)

    report_sets = {}
    overall_pairs = []
    for name, rows in rows_by_set.items():
        pipeline_on, pairs_on = evaluate_pipeline_rows(
            predictor, rows, settings, use_extraction=True)
        pipeline_off, _ = evaluate_pipeline_rows(
            predictor, rows, settings, use_extraction=False)
        overall_pairs.extend(pairs_on)
        raw_full = evaluate_raw_rows(
            model, tokenizer, device, rows, settings, use_extraction=False)
        raw_extracted = evaluate_raw_rows(
            model, tokenizer, device, rows, settings, use_extraction=True)
        report_sets[name] = {
            "n": len(rows),
            "pipeline_with_extraction": pipeline_on,
            "pipeline_without_extraction": pipeline_off,
            "raw_model_full_text": raw_full,
            "raw_model_extracted_question": raw_extracted,
            "extraction_gain": (pipeline_on["accuracy"]
                               - pipeline_off["accuracy"]),
        }

    overall = _metrics_from_pairs(overall_pairs)
    overall["math"] = {
        "n": sum(report_sets[name]["pipeline_with_extraction"]
                 ["math"]["n"] for name in set_names),
        "accuracy": _weighted([
            report_sets[name]["pipeline_with_extraction"]["math"]
            for name in set_names
            if report_sets[name]["pipeline_with_extraction"]["math"]["n"]
        ]) if any(report_sets[name]["pipeline_with_extraction"]
                 ["math"]["n"] for name in set_names) else None,
    }
    overall["non_math"] = {
        "n": sum(report_sets[name]["pipeline_with_extraction"]
                 ["non_math"]["n"] for name in set_names),
        "accuracy": _weighted([
            report_sets[name]["pipeline_with_extraction"]["non_math"]
            for name in set_names
            if report_sets[name]["pipeline_with_extraction"]
            ["non_math"]["n"]]),
    }
    overall["extraction_gain"] = _weighted([
        {**report_sets[name]["pipeline_with_extraction"],
         "accuracy": report_sets[name]["extraction_gain"]}
        for name in set_names
    ])
    version = read_version(checkpoint)
    return {
        "checkpoint": os.path.abspath(checkpoint),
        "version": version,
        "git": git_revision(ROOT),
        "settings": settings,
        "device": device,
        "frozen_manifest": {"path": MANIFEST_PATH, "ok": manifest_ok,
                           "message": manifest_message},
        "sets": report_sets,
        "overall": overall,
    }


def _markdown_report(report):
    def cell(value):
        return "-" if value is None else f"{value:.4f}"

    def count_cell(stats):
        if stats["accuracy"] is None:
            return "n/a"
        return f"{stats['accuracy']:.4f} ({stats['n']})"

    lines = [
        "# Pipeline evaluation",
        "",
        f"- checkpoint: `{report['checkpoint']}`",
        f"- version: `{report['version'].get('version', 'unknown')}`",
        f"- git: `{report['git']}`",
        f"- threshold: {report['settings'].get('min_confidence')}",
        f"- frozen manifest: {report['frozen_manifest']['message']}",
        "",
        "| set | n | pipeline | non-math | math | raw full | raw extracted | extraction gain | macro-F1 | ECE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, data in report["sets"].items():
        pipeline = data["pipeline_with_extraction"]
        raw_full = data["raw_model_full_text"]
        raw_extracted = data["raw_model_extracted_question"]
        lines.append(
            f"| {name} | {data['n']} | {cell(pipeline['accuracy'])} | "
            f"{count_cell(pipeline['non_math'])} | "
            f"{count_cell(pipeline['math'])} | "
            f"{cell(raw_full['accuracy'])} | {cell(raw_extracted['accuracy'])} | "
            f"{data['extraction_gain']:+.4f} | "
            f"{cell(pipeline['macro_f1'])} | {cell(pipeline['ece'])} |")
    overall = report["overall"]
    lines.append(
        f"| **overall** | **{overall['n']}** | **{cell(overall['accuracy'])}** | "
        f"**{count_cell(overall['non_math'])}** | "
        f"**{count_cell(overall['math'])}** | - | - | "
        f"**{overall['extraction_gain']:+.4f}** | "
        f"{cell(overall['macro_f1'])} | {cell(overall['ece'])} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=os.path.join(ROOT, "runs", "small_lm"))
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sets", default="realistic,adversarial,long,long_real,user,test")
    parser.add_argument("--json", default=None, help="write JSON here")
    parser.add_argument("--report-dir", default=os.path.join(ROOT, "runs", "reports"))
    parser.add_argument("--no-report", action="store_true",
                        help="do not write a JSON/Markdown report")
    parser.add_argument("--no-frozen", action="store_true",
                        help="skip the frozen TEST_DATA manifest check")
    parser.add_argument("--min-accuracy", type=float, default=None,
                        help="exit nonzero if overall pipeline accuracy is below this")
    args = parser.parse_args(argv)

    set_names = [name.strip() for name in args.sets.split(",") if name.strip()]
    settings = {
        "show_distribution": True,
        "min_confidence": args.threshold,
        "max_memory": 10,
        "language": "tr",
        "device": args.device,
        "force_prediction": False,
        "web_research": False,
        "auto_copy": False,
        "persistent_memory": False,
    }
    started = time.perf_counter()
    report = evaluate_checkpoint(
        args.checkpoint, settings, set_names, device=args.device,
        verify_manifest=not args.no_frozen)
    report["elapsed_sec"] = round(time.perf_counter() - started, 3)
    report["extraction"] = True

    print(_markdown_report(report))
    overall = report["overall"]
    print(f"\noverall accuracy: {overall['accuracy']:.4f} "
          f"(n={overall['n']}, non-math={overall['non_math']['accuracy']:.4f}, "
          f"math={overall['math']['accuracy']})")

    if not args.no_report:
        version = report["version"].get("version", "")
        if args.json:
            json_path = os.path.abspath(args.json)
            md_path = os.path.splitext(json_path)[0] + ".md"
        else:
            json_path, md_path = report_paths(
                args.report_dir, "pipeline_eval", version,
                f"{time.strftime('%Y%m%d-%H%M%S')}-{args.threshold:g}")
        os.makedirs(os.path.dirname(json_path), exist_ok=True)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(_markdown_report(report))
        print(f"report: {json_path}")

    if args.min_accuracy is not None and overall["accuracy"] < args.min_accuracy:
        print(f"FAIL: overall accuracy {overall['accuracy']:.4f} < "
              f"{args.min_accuracy:.4f}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())