"""Per-session conversation memory and settings.

Each browser keeps a session id in localStorage and sends it as
``X-Session-Id``; it maps to a private ConversationContext so one user's
memory never leaks into another's. Idle sessions expire and the store is
LRU-capped. Only the event loop thread touches this state.
"""

import time

from core.context import ConversationContext
from core.memory_store import load_entries
from core.settings import default_settings, load_settings, save_settings
from model.calibration import default_min_confidence

from .config import (MAX_SESSIONS, MEMORY_FILE, MODEL_DIR,
                     SESSION_TTL_SECONDS, SETTINGS_FILE)

SETTINGS = load_settings(
    SETTINGS_FILE,
    default_settings(min_confidence=default_min_confidence(str(MODEL_DIR))))
SESSIONS = {}
# Per-session overrides of SETTINGS; one user's changes never affect others.
SESSION_SETTINGS: dict[str, dict] = {}


def valid_session_id(sid) -> str:
    sid = str(sid or "").strip()
    if (not sid or len(sid) > 64
            or not all(c.isalnum() or c in "-_" for c in sid)):
        return ""
    return sid


def memory_owner(session_id: str) -> str:
    return session_id or "anonymous"


def get_session_settings(session_id: str) -> dict:
    """Return the global defaults merged with the session's overrides."""
    return {**SETTINGS, **SESSION_SETTINGS.get(session_id, {})}


def set_session_overrides(session_id: str, overrides: dict) -> None:
    SESSION_SETTINGS.pop(session_id, None)
    if overrides:
        if len(SESSION_SETTINGS) >= MAX_SESSIONS:
            SESSION_SETTINGS.pop(next(iter(SESSION_SETTINGS)))
        SESSION_SETTINGS[session_id] = overrides


def save_global_settings(settings: dict) -> None:
    """Persist settings shared by the web server and CLI."""
    SETTINGS.clear()
    SETTINGS.update(settings)
    save_settings(SETTINGS_FILE, SETTINGS)


def get_context(session_id: str, create: bool = True):
    """Return the ConversationContext bound to ``session_id``."""
    now = time.monotonic()
    stale = [key for key, entry in SESSIONS.items()
             if now - entry["last_seen"] > SESSION_TTL_SECONDS]
    for key in stale:
        del SESSIONS[key]
    entry = SESSIONS.get(session_id)
    if entry is None:
        if not create or not session_id:
            return None
        if len(SESSIONS) >= MAX_SESSIONS:
            del SESSIONS[min(SESSIONS, key=lambda k: SESSIONS[k]["last_seen"])]
        settings = get_session_settings(session_id)
        entry = {
            "context": ConversationContext(max_memory=settings["max_memory"]),
            "last_seen": now,
        }
        if settings.get("persistent_memory"):
            entry["context"].restore(load_entries(MEMORY_FILE, session_id))
        SESSIONS[session_id] = entry
    entry["last_seen"] = now
    return entry["context"]


def memory_size(session_id: str) -> int:
    ctx = get_context(session_id, create=False)
    return ctx.memory_size if ctx is not None else 0
