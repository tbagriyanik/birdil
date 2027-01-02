"""Optional persistent conversation memory.

Stores per-owner memory entry lists in a single JSON file so the CLI user
or each web session can opt into memory that survives restarts. The file
is a plain ``{owner: [entries]}`` mapping; every read/write degrades
gracefully to empty data on corruption.
"""

import json
from pathlib import Path

_MAX_OWNERS = 200
MAX_MEMORY_ENTRIES = 200


def _read_all(path) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _clean_entries(entries) -> list:
    cleaned = []
    for entry in entries or []:
        if not isinstance(entry, dict) or "question" not in entry:
            continue
        try:
            confidence = float(entry.get("confidence", 0.0) or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        cleaned.append({
            "question": str(entry["question"]),
            "label": str(entry.get("label", "")),
            "confidence": confidence,
        })
    return cleaned


def load_entries(path, owner: str, limit: int = MAX_MEMORY_ENTRIES) -> list:
    """Return the persisted memory entries for ``owner`` (oldest first)."""
    entries = _read_all(path).get(owner)
    if not isinstance(entries, list):
        return []
    return _clean_entries(entries)[-max(1, int(limit)):]


def save_entries(path, owner: str, entries,
                 limit: int = MAX_MEMORY_ENTRIES) -> None:
    """Persist ``entries`` for ``owner``, keeping the file bounded."""
    data = _read_all(path)
    if owner not in data and len(data) >= _MAX_OWNERS:
        # Drop the stalest-looking owners first (insertion order is not
        # tracked, so simply remove arbitrary oldest keys).
        for key in list(data)[: len(data) - _MAX_OWNERS + 1]:
            del data[key]
    data[owner] = _clean_entries(entries)[-max(1, int(limit)):]
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
