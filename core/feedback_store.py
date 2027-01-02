"""Persistent, bounded storage for web answer feedback."""

import json
from datetime import datetime, timezone
from pathlib import Path

# Keep the feedback file bounded on the free deployment. Oldest entries are
# discarded first when this limit is exceeded.
MAX_FEEDBACK = 1000


def save_feedback(path, owner: str, entry: dict) -> None:
    file_path = Path(path)
    try:
        data = json.loads(file_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        data = []
    if not isinstance(data, list):
        data = []
    data.append({
        "session_id": owner,
        "question": str(entry.get("question", ""))[:2000],
        "answer": str(entry.get("answer", ""))[:2000],
        "label": str(entry.get("label", ""))[:100],
        "rating": entry["rating"],
        "model_confidence": entry.get("model_confidence"),
        "model_label_id": entry.get("model_label_id"),
        "evaluation": entry.get("evaluation", "unreviewed"),
        "created_at": datetime.now(timezone.utc).isoformat(),
    })
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(json.dumps(data[-MAX_FEEDBACK:], ensure_ascii=False,
                                    indent=1), encoding="utf-8")


def feedback_totals(path, question: str = "") -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        data = []
    if not isinstance(data, list):
        data = []
    entries = [item for item in data if isinstance(item, dict)
               and (not question or item.get("question") == question)]
    positive = sum(item.get("rating") == "positive" for item in entries)
    negative = sum(item.get("rating") == "negative" for item in entries)
    total = positive + negative
    return {"positive": positive, "negative": negative, "total": total}
