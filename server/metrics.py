"""Read-only model evaluation summaries for operators."""

import html
import json
from pathlib import Path

_META_KEYS = {"report", "model_version", "dataset_id", "dataset_hash", "timestamp"}


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _load_reports(reports_dir: Path) -> list:
    if not reports_dir.exists() or not reports_dir.is_dir():
        return []
    rows = []
    for path in reports_dir.glob("eval*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            mtime = path.stat().st_mtime
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        row = {
            "report": path.name,
            "model_version": data.get("model_version"),
            "dataset_id": data.get("dataset_id") or data.get("dataset"),
            "dataset_hash": data.get("dataset_hash"),
            "timestamp": data.get("timestamp") or data.get("created_at") or mtime,
        }
        has_metrics = False
        for name, value in data.items():
            if isinstance(value, dict) and "accuracy" in value:
                row[name] = {
                    "n": value.get("n"),
                    "accuracy": value.get("accuracy") if _is_number(value.get("accuracy")) else None,
                    "macro_f1": value.get("macro_f1") if _is_number(value.get("macro_f1")) else None,
                }
                has_metrics = True
        if has_metrics:
            rows.append((str(row["timestamp"]), mtime, row))
    rows.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in rows]


def evaluation_summary(reports_dir: Path) -> list:
    return _load_reports(reports_dir)[-20:]


def _compute_delta(baseline: dict, candidate: dict) -> dict:
    delta = {}
    for name in set(baseline) & set(candidate):
        if name in _META_KEYS:
            continue
        b_val = baseline[name]
        c_val = candidate[name]
        if not (isinstance(b_val, dict) and isinstance(c_val, dict)):
            continue
        metric_delta = {}
        for metric in ("accuracy", "macro_f1"):
            bv = b_val.get(metric)
            cv = c_val.get(metric)
            if _is_number(bv) and _is_number(cv):
                metric_delta[metric] = round(cv - bv, 6)
        if metric_delta:
            delta[name] = metric_delta
    return delta


def ab_summary(reports_dir: Path) -> dict:
    reports = _load_reports(reports_dir)
    if len(reports) < 2:
        return {"baseline": None, "candidate": None, "delta": {}, "reason": "insufficient_reports"}

    # Prefer the most recent pair sharing dataset_id (and matching dataset_hash
    # when present) with distinct, non-null model_version values.
    for i in range(len(reports) - 1, -1, -1):
        cand = reports[i]
        cand_ds = cand.get("dataset_id")
        cand_hash = cand.get("dataset_hash")
        cand_ver = cand.get("model_version")
        if cand_ds is None or cand_ver is None:
            continue
        for j in range(i - 1, -1, -1):
            base = reports[j]
            base_ver = base.get("model_version")
            if base.get("dataset_id") != cand_ds:
                continue
            if base_ver is None or base_ver == cand_ver:
                continue
            base_hash = base.get("dataset_hash")
            if (cand_hash is not None or base_hash is not None) and base_hash != cand_hash:
                continue
            return {
                "baseline": base,
                "candidate": cand,
                "delta": _compute_delta(base, cand),
            }

    return {"baseline": None, "candidate": None, "delta": {}, "reason": "no_matching_pair"}


def performance_history_svg(reports_dir: Path, metric: str = "accuracy") -> str:
    """Render a lightweight SVG chart of evaluation history across reports."""
    rows = evaluation_summary(reports_dir)
    points = []
    for row in rows:
        weighted_sum = 0.0
        weight_total = 0
        fallback_values = []
        for k, v in row.items():
            if k in _META_KEYS or not isinstance(v, dict):
                continue
            val = v.get(metric)
            if not _is_number(val):
                continue
            fallback_values.append(val)
            n = v.get("n")
            if _is_number(n) and n > 0:
                weighted_sum += val * n
                weight_total += n
        if weight_total > 0:
            score = weighted_sum / weight_total
        elif fallback_values:
            score = sum(fallback_values) / len(fallback_values)
        else:
            continue
        label = str(row.get("model_version") or row.get("report") or "")
        points.append((label, score))

    width, height, pad = 640, 220, 40
    if not points:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">'
            '<text x="20" y="110" font-family="sans-serif" font-size="14" fill="#666">'
            'No evaluation data available</text></svg>'
        )

    inner_w = width - 2 * pad
    inner_h = height - 2 * pad
    step = inner_w / max(1, len(points) - 1)
    coords = [
        (pad + i * step, pad + inner_h * (1.0 - max(0.0, min(1.0, val))))
        for i, (_, val) in enumerate(points)
    ]
    polyline = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
    circles = "".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="#2563eb">'
        f'<title>{html.escape(label, quote=True)}: {val:.3f}</title></circle>'
        for (x, y), (label, val) in zip(coords, points)
    )
    safe_metric = html.escape(metric, quote=True)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">'
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>'
        f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{height - pad}" stroke="#cbd5e1"/>'
        f'<line x1="{pad}" y1="{height - pad}" x2="{width - pad}" y2="{height - pad}" stroke="#cbd5e1"/>'
        f'<text x="{pad}" y="22" font-family="sans-serif" font-size="13" fill="#0f172a">'
        f'Model {safe_metric} history ({len(points)} reports)</text>'
        f'<polyline fill="none" stroke="#2563eb" stroke-width="2" points="{polyline}"/>'
        f'{circles}</svg>'
    )
