"""Persistent, bounded storage for web answer feedback."""

import json
from datetime import datetime, timezone
from pathlib import Path

MAX_FEEDBACK = 10000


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
        "created_at": datetime.now(timezone.utc).isoformat(),
    })
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(json.dumps(data[-MAX_FEEDBACK:], ensure_ascii=False,
                                    indent=1), encoding="utf-8")
