"""Read-only model evaluation summaries for operators."""

import json
from pathlib import Path


def evaluation_summary(reports_dir: Path) -> list:
    rows = []
    for path in sorted(reports_dir.glob("eval*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        row = {"report": path.name}
        for name, value in data.items():
            if isinstance(value, dict) and "accuracy" in value:
                row[name] = {"n": value.get("n"), "accuracy": value.get("accuracy"),
                             "macro_f1": value.get("macro_f1")}
        if row.keys() != {"report"}:
            rows.append(row)
    return rows[-20:]


def ab_summary(reports_dir: Path) -> dict:
    reports = evaluation_summary(reports_dir)
    if len(reports) < 2:
        return {"baseline": None, "candidate": None, "delta": {}}
    baseline, candidate = reports[-2:]
    delta = {}
    for name in set(baseline) & set(candidate):
        if name == "report":
            continue
        if isinstance(baseline[name], dict) and isinstance(candidate[name], dict):
            delta[name] = {
                metric: candidate[name].get(metric, 0) - baseline[name].get(metric, 0)
                for metric in ("accuracy", "macro_f1")
            }
    return {"baseline": baseline, "candidate": candidate, "delta": delta}
