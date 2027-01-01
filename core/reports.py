"""Training and evaluation report writers (JSON + Markdown).

Reports land in ``runs/reports/`` as ``<kind>_<version>_<timestamp>.{json,md}``
so every run leaves a comparable, human-readable trace next to the metrics the
scripts already print.
"""

import json
import os

from model.versioning import report_paths


def _write_text(path: str, text: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def write_report(report_dir: str, kind: str, payload: dict,
                 markdown: str, file_version: str = None) -> tuple:
    """Write ``payload`` as JSON and ``markdown`` as .md; return paths.

    ``file_version`` controls the version embedded in the file name; it
    defaults to ``payload["version"]``. Pass an empty string to rely on the
    timestamp alone (timestamped versions would otherwise duplicate it).
    """
    version = payload.get("version", "") if file_version is None \
        else file_version
    json_path, md_path = report_paths(report_dir, kind, version)
    os.makedirs(report_dir, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    _write_text(md_path, markdown)
    return json_path, md_path


def _fmt(value, digits=4):
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def train_report_markdown(report: dict) -> str:
    lines = [
        f"# Training report — {report.get('version', 'unversioned')}",
        "",
        f"- Created: {report.get('created_at', '')}",
        f"- Git: {report.get('git') or 'unknown'}",
        f"- Device: {report.get('device', '')} | torch {report.get('torch', '')}",
        "",
        "## Config",
        "",
        "| Arg | Value |",
        "|---|---|",
    ]
    for key in ("epochs", "batch_size", "lr", "max_len", "patience",
                "d_model", "nhead", "num_layers", "dim_feedforward",
                "dropout", "label_smoothing", "seed"):
        if key in report.get("args", {}):
            lines.append(f"| {key} | {_fmt(report['args'][key])} |")
    data = report.get("data", {})
    lines += [
        "",
        f"Train/eval samples: {data.get('train', '?')} / {data.get('eval', '?')} "
        f"| vocab {data.get('vocab', '?')} | classes {data.get('classes', '?')}",
        "",
        "## Result",
        "",
        f"- Epochs run: {report.get('epochs_run', '?')} "
        f"(early stop: {report.get('stopped_early', False)})",
        f"- Best eval accuracy: {_fmt(report.get('best_eval_acc'))} "
        f"(loss {_fmt(report.get('best_eval_loss'))})",
        f"- Params: {report.get('model', {}).get('num_params', '?'):,}",
        "",
    ]
    calibration = report.get("calibration")
    if calibration:
        lines += [
            "## Calibration",
            "",
            f"- temperature: {_fmt(calibration.get('temperature'), 3)}",
            f"- min_confidence: {_fmt(calibration.get('min_confidence'), 2)}",
            f"- ECE: {_fmt(calibration.get('ece_raw'))} -> "
            f"{_fmt(calibration.get('ece_calibrated'))}",
            f"- Brier: {_fmt(calibration.get('brier_raw'))} -> "
            f"{_fmt(calibration.get('brier_calibrated'))}",
            f"- NLL: {_fmt(calibration.get('nll_raw'))} -> "
            f"{_fmt(calibration.get('nll_calibrated'))}",
            f"- threshold coverage: {_fmt(calibration.get('threshold_coverage'))} "
            f"| answered acc: {_fmt(calibration.get('threshold_answered_accuracy'))}",
            "",
        ]
    history = report.get("history") or []
    if history:
        lines += [
            "## Epochs",
            "",
            "| epoch | train_loss | train_acc | eval_loss | eval_acc | lr |",
            "|---|---|---|---|---|---|",
        ]
        for h in history:
            lines.append(
                f"| {h.get('epoch')} | {_fmt(h.get('train_loss'))} | "
                f"{_fmt(h.get('train_acc'))} | {_fmt(h.get('eval_loss'))} | "
                f"{_fmt(h.get('eval_acc'))} | {_fmt(h.get('lr'), 2)} |")
        lines.append("")
    return "\n".join(lines)


def eval_report_markdown(report: dict) -> str:
    results = report.get("results", {})
    errors_by_set = report.get("errors", {})
    lines = [
        f"# Evaluation report — {report.get('model_version') or 'unversioned'}",
        "",
        f"- Created: {report.get('created_at', '')}",
        f"- Model dir: `{report.get('model_dir', '')}`",
        f"- Device: {report.get('device', '')}",
        "",
        "| set | n | accuracy | macro-F1 | ECE | Brier |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    def _errors(name, res):
        errors = errors_by_set.get(name)
        return res.get("errors", []) if errors is None else errors

    total_n = total_correct = 0
    for name, res in results.items():
        n = res.get("n", 0)
        correct = n - len(_errors(name, res))
        total_n += n
        total_correct += correct
        lines.append(
            f"| {name} | {n} | {_fmt(res.get('accuracy'), 3)} | "
            f"{_fmt(res.get('macro_f1'), 3)} | {_fmt(res.get('ece'), 3)} | "
            f"{_fmt(res.get('brier'), 3)} |")
    if total_n:
        lines += [
            "",
            f"**Overall:** {total_correct}/{total_n} = "
            f"{_fmt(total_correct / total_n, 3)}",
        ]
    for name, res in results.items():
        lines += [
            "",
            f"## {name}",
            "",
            "| class | n | precision | recall | F1 |",
            "|---|---:|---:|---:|---:|",
        ]
        labels = res.get("labels") or {0: "evet/yes", 1: "hayır/no",
                                       2: "bilmiyorum/unsure"}
        for cls, metric in res.get("per_class", {}).items():
            lines.append(
                f"| {labels.get(int(cls), cls)} | {metric.get('support', 0)} | "
                f"{_fmt(metric.get('precision'), 3)} | "
                f"{_fmt(metric.get('recall'), 3)} | {_fmt(metric.get('f1'), 3)} |")
        errors = _errors(name, res)
        if errors:
            lines += ["", f"Errors ({len(errors)}):", ""]
            for err in errors[:20]:
                probs = ", ".join(f"{p:.2f}" for p in err.get("probs", []))
                lines.append(
                    f"- `{err.get('text', '')}` expected={err.get('expected')} "
                    f"got={err.get('predicted')} probs=[{probs}] "
                    f"({err.get('note', '')})")
            if len(errors) > 20:
                lines.append(f"- ... and {len(errors) - 20} more")
    return "\n".join(lines) + "\n"
