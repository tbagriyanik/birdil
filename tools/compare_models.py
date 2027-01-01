#!/usr/bin/env python
"""Compare two BirdiL checkpoints on the same evaluation sets.

Usage:
    python tools/compare_models.py \
        --checkpoint-a runs/small_lm \
        --checkpoint-b runs/small_lm_old \
        --threshold 0.0

The comparison uses the pipeline with long-question extraction and reports
overall/per-set accuracy, macro-F1, ECE, non-math/math splits, per-class
correct counts, and confusion-matrix changes. The frozen TEST_DATA manifest is
checked unless --no-frozen is passed.
"""

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tools.evaluate_pipeline import (  # noqa: E402
    evaluate_checkpoint, report_paths)


def _metrics(report, set_name=None):
    if set_name is None:
        return report["overall"]
    return report["sets"][set_name]["pipeline_with_extraction"]


def _confusion_map(metrics):
    return {key: int(value) for key, value in metrics.get("confusion", {}).items()}


def _class_rows(metrics):
    return {name: dict(values) for name, values in metrics.get("per_class", {}).items()}


def compare_reports(a, b):
    """Return a JSON-serializable diff between two evaluation reports."""
    common_sets = [name for name in a.get("sets", {}) if name in b.get("sets", {})]
    overall_a = a["overall"]
    overall_b = b["overall"]

    def delta(key):
        av = overall_a.get(key)
        bv = overall_b.get(key)
        if isinstance(av, (int, float)) and isinstance(bv, (int, float)):
            return bv - av
        return None

    overall = {
        "n_a": overall_a.get("n"),
        "n_b": overall_b.get("n"),
        "accuracy": {"a": overall_a.get("accuracy"), "b": overall_b.get("accuracy"),
                     "delta": delta("accuracy")},
        "macro_f1": {"a": overall_a.get("macro_f1"), "b": overall_b.get("macro_f1"),
                     "delta": delta("macro_f1")},
        "ece": {"a": overall_a.get("ece"), "b": overall_b.get("ece"),
                "delta": delta("ece")},
        "non_math_accuracy": {
            "a": overall_a.get("non_math", {}).get("accuracy"),
            "b": overall_b.get("non_math", {}).get("accuracy"),
            "delta": (overall_b.get("non_math", {}).get("accuracy")
                      - overall_a.get("non_math", {}).get("accuracy")
                      if overall_a.get("non_math", {}).get("accuracy") is not None
                      and overall_b.get("non_math", {}).get("accuracy") is not None
                      else None),
        },
        "math_accuracy": {
            "a": overall_a.get("math", {}).get("accuracy"),
            "b": overall_b.get("math", {}).get("accuracy"),
            "delta": (overall_b.get("math", {}).get("accuracy")
                      - overall_a.get("math", {}).get("accuracy")
                      if overall_a.get("math", {}).get("accuracy") is not None
                      and overall_b.get("math", {}).get("accuracy") is not None
                      else None),
        },
        "extraction_gain": {
            "a": overall_a.get("extraction_gain"),
            "b": overall_b.get("extraction_gain"),
            "delta": (overall_b.get("extraction_gain")
                      - overall_a.get("extraction_gain")
                      if overall_a.get("extraction_gain") is not None
                      and overall_b.get("extraction_gain") is not None else None),
        },
    }

    set_rows = []
    confusion_changes = []
    for name in common_sets:
        ma = _metrics(a, name)
        mb = _metrics(b, name)
        row = {
            "set": name,
            "n": ma.get("n"),
            "accuracy": {"a": ma.get("accuracy"), "b": mb.get("accuracy"),
                         "delta": (mb.get("accuracy") - ma.get("accuracy")
                                   if ma.get("accuracy") is not None
                                   and mb.get("accuracy") is not None else None)},
            "macro_f1": {"a": ma.get("macro_f1"), "b": mb.get("macro_f1"),
                         "delta": (mb.get("macro_f1") - ma.get("macro_f1")
                                   if ma.get("macro_f1") is not None
                                   and mb.get("macro_f1") is not None else None)},
            "ece": {"a": ma.get("ece"), "b": mb.get("ece"),
                    "delta": (mb.get("ece") - ma.get("ece")
                              if ma.get("ece") is not None
                              and mb.get("ece") is not None else None)},
            "non_math_accuracy": {
                "a": ma.get("non_math", {}).get("accuracy"),
                "b": mb.get("non_math", {}).get("accuracy"),
            },
            "math_accuracy": {
                "a": ma.get("math", {}).get("accuracy"),
                "b": mb.get("math", {}).get("accuracy"),
            },
            "class_correct_delta": {
                label: mb.get("per_class", {}).get(label, {}).get("correct", 0)
                - ma.get("per_class", {}).get(label, {}).get("correct", 0)
                for label in sorted(set(ma.get("per_class", {}))
                                    | set(mb.get("per_class", {})))
            },
        }
        set_rows.append(row)

        confusion_a = _confusion_map(ma)
        confusion_b = _confusion_map(mb)
        for key in sorted(set(confusion_a) | set(confusion_b)):
            av = confusion_a.get(key, 0)
            bv = confusion_b.get(key, 0)
            if av != bv:
                confusion_changes.append({
                    "set": name, "transition": key, "a": av, "b": bv,
                    "delta": bv - av,
                })

    confusion_a = _confusion_map(overall_a)
    confusion_b = _confusion_map(overall_b)
    for key in sorted(set(confusion_a) | set(confusion_b)):
        av = confusion_a.get(key, 0)
        bv = confusion_b.get(key, 0)
        if av != bv:
            confusion_changes.append({
                "set": "overall", "transition": key, "a": av, "b": bv,
                "delta": bv - av,
            })
    confusion_changes.sort(key=lambda item: (-abs(item["delta"]), item["set"],
                                            item["transition"]))

    class_errors = []
    for label in sorted(set(overall_a.get("per_class", {}))
                       | set(overall_b.get("per_class", {}))):
        ac = overall_a.get("per_class", {}).get(label, {}).get("correct", 0)
        bc = overall_b.get("per_class", {}).get(label, {}).get("correct", 0)
        if bc != ac:
            class_errors.append({"label": label, "a_correct": ac, "b_correct": bc,
                                 "delta": bc - ac})

    return {
        "checkpoint_a": a.get("checkpoint"),
        "checkpoint_b": b.get("checkpoint"),
        "version_a": a.get("version", {}).get("version"),
        "version_b": b.get("version", {}).get("version"),
        "threshold": a.get("settings", {}).get("min_confidence"),
        "overall": overall,
        "sets": set_rows,
        "class_errors": class_errors,
        "confusion_changes": confusion_changes[:50],
        "confusion_change_count": len(confusion_changes),
    }


def _markdown(diff):
    lines = [
        "# Model comparison",
        "",
        f"- A: `{diff['checkpoint_a']}` ({diff['version_a']})",
        f"- B: `{diff['checkpoint_b']}` ({diff['version_b']})",
        f"- threshold: {diff['threshold']}",
        "",
        "| set | n | A acc | B acc | delta | A macro-F1 | B macro-F1 | delta ECE | class correct delta |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in diff["sets"]:
        class_delta = row["class_correct_delta"]
        class_text = ", ".join(f"{k}: {v:+d}" for k, v in class_delta.items() if v)
        lines.append(
            f"| {row['set']} | {row['n']} | {row['accuracy']['a']:.4f} | "
            f"{row['accuracy']['b']:.4f} | {row['accuracy']['delta']:+.4f} | "
            f"{row['macro_f1']['a']:.4f} | {row['macro_f1']['b']:.4f} | "
            f"{row['ece']['delta']:+.4f} | {class_text or '-'} |")
    overall = diff["overall"]
    lines.append(
        f"| **overall** | **{overall['n_b']}** | "
        f"**{overall['accuracy']['a']:.4f}** | **{overall['accuracy']['b']:.4f}** | "
        f"**{overall['accuracy']['delta']:+.4f}** | - | - | - | - |")
    lines.extend(["", "## Confusion changes (top 20)", "",
                 "| set | transition | A | B | delta |", "|---|---|---:|---:|---:|"])
    for item in diff["confusion_changes"][:20]:
        lines.append(f"| {item['set']} | `{item['transition']}` | {item['a']} | "
                     f"{item['b']} | {item['delta']:+d} |")
    if not diff["confusion_changes"]:
        lines.append("| - | - | - | - | - |")
    if diff["class_errors"]:
        lines.extend(["", "## Overall class-correct changes", "",
                      "| label | A correct | B correct | delta |", "|---|---:|---:|---:|"])
        for item in diff["class_errors"]:
            lines.append(f"| {item['label']} | {item['a_correct']} | "
                         f"{item['b_correct']} | {item['delta']:+d} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-a", required=True)
    parser.add_argument("--checkpoint-b", required=True)
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sets", default="realistic,adversarial,long,long_real,user,test")
    parser.add_argument("--json", default=None)
    parser.add_argument("--report-dir", default=os.path.join(ROOT, "runs", "reports"))
    parser.add_argument("--no-report", action="store_true")
    parser.add_argument("--no-frozen", action="store_true")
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
    report_a = evaluate_checkpoint(
        args.checkpoint_a, settings, set_names, device=args.device,
        verify_manifest=not args.no_frozen)
    report_b = evaluate_checkpoint(
        args.checkpoint_b, settings, set_names, device=args.device,
        verify_manifest=not args.no_frozen)
    diff = compare_reports(report_a, report_b)
    print(_markdown(diff))

    if not args.no_report:
        if args.json:
            json_path = os.path.abspath(args.json)
        else:
            json_path, _ = report_paths(
                args.report_dir, "model_compare",
                f"{report_a.get('version', {}).get('version', 'a')}_"
                f"{report_b.get('version', {}).get('version', 'b')}_"
                f"{time.strftime('%Y%m%d-%H%M%S')}")
        os.makedirs(os.path.dirname(json_path), exist_ok=True)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(diff, f, ensure_ascii=False, indent=2)
        print(f"report: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())