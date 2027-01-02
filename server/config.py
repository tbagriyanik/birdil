"""Paths, environment variables and request limits of the web server."""

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT_DIR / "static"
MODEL_DIR = ROOT_DIR / "runs" / "small_lm"
REPORTS_DIR = ROOT_DIR / "runs" / "reports"
SETTINGS_FILE = MODEL_DIR / "settings.json"
MEMORY_FILE = MODEL_DIR / "memory.json"
FEEDBACK_FILE = MODEL_DIR / "feedback.json"

HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "8080"))
STRICT_PORT = os.environ.get("BIRDIL_STRICT_PORT") == "1"
# Header the reverse proxy overwrites with the real client address.
CLIENT_IP_HEADER = os.environ.get("BIRDIL_CLIENT_IP_HEADER", "X-Forwarded-For").strip()

SESSION_TTL_SECONDS = 30 * 60
MAX_SESSIONS = 500

MAX_BODY_BYTES = 64 * 1024
BODY_TIMEOUT_SECONDS = 15.0
MAX_MESSAGE_CHARS = 2000
CHAT_RATE_LIMIT = 30
CHAT_RATE_WINDOW = 60.0
MAX_TRACKED_IPS = 10000
