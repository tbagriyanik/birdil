"""Shared settings persistence for the CLI and web frontends.

Both frontends store their settings in the same JSON file, so loading,
validation and saving live here to keep the two from drifting apart.
"""

import json
from pathlib import Path

BASE_DEFAULT_SETTINGS = {
    "show_distribution": True,
    "min_confidence": 0.3,
    "max_memory": 10,
    "language": "tr",
    "device": "auto",
    "force_prediction": False,
    "web_research": False,
    "auto_copy": False,
    "persistent_memory": False,
}


def default_settings(**overrides) -> dict:
    """Return a fresh copy of the base defaults with optional overrides."""
    settings = dict(BASE_DEFAULT_SETTINGS)
    settings.update(overrides)
    return settings


def sanitize(settings: dict, defaults: dict) -> dict:
    """Coerce and clamp a settings mapping, falling back to ``defaults``."""
    merged = dict(defaults)
    merged.update(settings)

    merged["show_distribution"] = bool(
        merged.get("show_distribution", defaults["show_distribution"]))
    merged["force_prediction"] = bool(
        merged.get("force_prediction", defaults["force_prediction"]))
    merged["web_research"] = bool(
        merged.get("web_research", defaults.get("web_research", False)))
    merged["auto_copy"] = bool(
        merged.get("auto_copy", defaults.get("auto_copy", False)))
    merged["persistent_memory"] = bool(
        merged.get("persistent_memory", defaults.get("persistent_memory", False)))
    try:
        merged["min_confidence"] = max(
            0.0, min(1.0, float(merged.get("min_confidence", defaults["min_confidence"]))))
    except (TypeError, ValueError):
        merged["min_confidence"] = defaults["min_confidence"]
    try:
        merged["max_memory"] = max(
            1, min(100, int(merged.get("max_memory", defaults["max_memory"]))))
    except (TypeError, ValueError):
        merged["max_memory"] = defaults["max_memory"]
    if merged.get("language") not in ("tr", "en"):
        merged["language"] = defaults.get("language", "tr")
    if merged.get("device") not in ("auto", "cpu", "cuda", "gpu"):
        merged["device"] = defaults.get("device", "auto")
    if merged["device"] == "gpu":
        merged["device"] = "cuda"
    return merged


def load_settings(path, defaults: dict = None) -> dict:
    """Load settings from ``path``, falling back to ``defaults`` per field."""
    defaults = dict(defaults or BASE_DEFAULT_SETTINGS)
    settings = dict(defaults)
    file_path = Path(path)
    if file_path.exists():
        try:
            saved = json.loads(file_path.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                settings.update(saved)
        except (OSError, json.JSONDecodeError):
            pass
    return sanitize(settings, defaults)


def save_settings(path, settings: dict) -> None:
    """Persist ``settings`` to ``path`` as JSON."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(
        json.dumps(settings, indent=2, ensure_ascii=False), encoding="utf-8")
