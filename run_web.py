"""Simple zero-dependency Web UI for birdil (chat + settings).

Run:
    py run_web.py
Then open the printed URL in your browser.
"""

import json
import os
import sys
import threading
import time
import uuid
import urllib.parse
from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer
from queue import Empty, Full, Queue
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

from core.context import ConversationContext
from core.memory_store import load_entries, save_entries
from core.pipeline import Predictor, should_show_web_results
from core.responses import get_varied_response
from core.settings import default_settings, load_settings, save_settings
from core.web_research import (cached_web_research, clear_cache,
                               pick_web_answer, web_research)
from model.calibration import default_min_confidence
from model.small_lm import load_model, resolve_device
from model.versioning import read_version

MODEL_DIR = ROOT_DIR / "runs" / "small_lm"
SETTINGS_FILE = MODEL_DIR / "settings.json"
MEMORY_FILE = MODEL_DIR / "memory.json"
HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "8080"))
STRICT_PORT = os.environ.get("BIRDIL_STRICT_PORT") == "1"
BOUND_PORT = None

WEB_DEFAULTS = default_settings(
    min_confidence=default_min_confidence(str(MODEL_DIR)))
SETTINGS = load_settings(SETTINGS_FILE, WEB_DEFAULTS)
MODEL = TOKENIZER = LABEL_NAMES = None
DEVICE = "unavailable"
# BIRDIL_DEVICE overrides the persisted device setting (useful for tests/CI).
_requested_device = os.environ.get("BIRDIL_DEVICE") or SETTINGS["device"]
try:
    DEVICE = resolve_device(_requested_device)
except (ValueError, RuntimeError):
    try:
        DEVICE = resolve_device("auto")
    except (ValueError, RuntimeError):
        DEVICE = "unavailable"
if DEVICE != "unavailable":
    try:
        MODEL, TOKENIZER, LABEL_NAMES = load_model(
            str(MODEL_DIR), device=str(DEVICE))
    except Exception as exc:  # keep the server up; /api/chat reports 503
        print(f"Model yüklenemedi / Model failed to load: {exc}")
        DEVICE = "unavailable"
PREDICTOR = (Predictor(MODEL, TOKENIZER, DEVICE, LABEL_NAMES)
             if MODEL is not None else None)
STATE_LOCK = threading.RLock()

# Per-session conversation memory. Each browser keeps a session id in
# localStorage and sends it as ``X-Session-Id``; the server maps it to a
# private ConversationContext so one user's memory never leaks into
# another's. Idle sessions expire and the store is LRU-capped.
SESSION_TTL_SECONDS = 30 * 60
MAX_SESSIONS = 500
SESSIONS = {}
# Per-session settings override the global defaults; missing keys fall back
# to BASE_DEFAULTS so changes by one user never affect others.
SESSION_SETTINGS: dict[str, dict] = {}


def _valid_session_id(sid) -> str:
    sid = str(sid or "").strip()
    if (not sid or len(sid) > 64
            or not all(c.isalnum() or c in "-_" for c in sid)):
        return ""
    return sid


def _session_id(handler) -> str:
    return _valid_session_id(handler.headers.get("X-Session-Id"))


def _get_context(session_id: str, create: bool = True):
    """Return the ConversationContext bound to ``session_id``."""
    now = time.monotonic()
    with STATE_LOCK:
        stale = [key for key, entry in SESSIONS.items()
                 if now - entry["last_seen"] > SESSION_TTL_SECONDS]
        for key in stale:
            del SESSIONS[key]
        entry = SESSIONS.get(session_id)
        if entry is None:
            if not create or not session_id:
                return None
            if len(SESSIONS) >= MAX_SESSIONS:
                oldest = min(SESSIONS, key=lambda k: SESSIONS[k]["last_seen"])
                del SESSIONS[oldest]
            entry = {
                "context": ConversationContext(
                                max_memory=_get_session_settings(session_id)["max_memory"]),
                "last_seen": now,
            }
            if _get_session_settings(session_id).get("persistent_memory"):
                entry["context"].restore(
                    load_entries(MEMORY_FILE, session_id or "anonymous"))
            SESSIONS[session_id] = entry
        entry["last_seen"] = now
        return entry["context"]


def _memory_size(session_id: str) -> int:
    ctx = _get_context(session_id, create=False)
    return ctx.memory_size if ctx is not None else 0


def _get_session_settings(session_id: str) -> dict:
    """Return per-session settings merged with global defaults.

    Per-session settings take precedence; missing keys fall back to
    the current global ``SETTINGS`` so that one user's changes never
    affect another user.
    """
    global SESSION_SETTINGS
    with STATE_LOCK:
        s = SESSION_SETTINGS.get(session_id, {})
        # Start with a copy of global defaults, then apply per-session overrides
        merged = dict(SETTINGS)
        merged.update(s)
        return merged


# Request limits: bodies are capped before parsing, chat messages have a
# length limit, and /api/chat is rate-limited per client IP with a sliding
# window so a single client cannot monopolize the model.
MAX_BODY_BYTES = 64 * 1024
MAX_MESSAGE_CHARS = 2000
CHAT_RATE_LIMIT = 30
CHAT_RATE_WINDOW = 60.0
MAX_TRACKED_IPS = 10000


class PayloadTooLarge(Exception):
    pass


def _setting_bool(value):
    """Parse API booleans without Python's ``bool('false')`` trap."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().casefold()
        if text in {"true", "1", "yes", "on", "evet"}:
            return True
        if text in {"false", "0", "no", "off", "hayır", "hayir"}:
            return False
    raise ValueError("Boolean setting must be true or false")


_rate_lock = threading.Lock()
_rate_hits = {}


def _rate_limited(ip: str) -> bool:
    """Sliding-window rate limit; returns True when the IP is over budget."""
    now = time.monotonic()
    with _rate_lock:
        hits = _rate_hits.get(ip)
        if hits is None:
            if len(_rate_hits) >= MAX_TRACKED_IPS:
                cutoff = now - CHAT_RATE_WINDOW
                for key in [k for k, v in _rate_hits.items()
                            if not v or v[-1] < cutoff]:
                    del _rate_hits[key]
                if len(_rate_hits) >= MAX_TRACKED_IPS:
                    _rate_hits.pop(next(iter(_rate_hits)))
            hits = _rate_hits[ip] = deque()
        while hits and now - hits[0] > CHAT_RATE_WINDOW:
            hits.popleft()
        if len(hits) >= CHAT_RATE_LIMIT:
            return True
        hits.append(now)
        return False

# Web research runs in a dedicated worker queue so slow or timing-out network
# calls never block the single-threaded HTTP/torch inference loop. Completed
# jobs are kept briefly for clients to poll via GET /api/web_research.
RESEARCH_QUEUE_MAX = 64
RESEARCH_JOB_TTL = 120.0
RESEARCH_JOBS_MAX = 256
_research_queue = Queue(maxsize=RESEARCH_QUEUE_MAX)
_research_jobs = {}
_research_lock = threading.Lock()
_research_seq = 0


def _research_worker():
    while True:
        job_id, query = _research_queue.get()
        try:
            try:
                results = web_research(query)
                answer = pick_web_answer(results, query)
            except Exception:
                results, answer = [], ""
            with _research_lock:
                owner = _research_jobs.get(job_id, {}).get("owner", "")
                _research_jobs[job_id] = {
                    "done": True,
                    "created": time.monotonic(),
                    "results": results,
                    "answer": answer,
                    "owner": owner,
                }
                while len(_research_jobs) > RESEARCH_JOBS_MAX:
                    oldest = min(_research_jobs,
                                 key=lambda k: _research_jobs[k]["created"])
                    del _research_jobs[oldest]
        finally:
            _research_queue.task_done()


def _prune_research_jobs(now: float) -> None:
    expired = [key for key, job in _research_jobs.items()
               if now - job["created"] > RESEARCH_JOB_TTL]
    for key in expired:
        del _research_jobs[key]


def _enqueue_research(query: str, owner: str = "") -> str:
    """Queue a web lookup; return its job id (empty when the queue is full)."""
    global _research_seq
    with _research_lock:
        now = time.monotonic()
        _prune_research_jobs(now)
        _research_seq += 1
        # The sequence is useful for diagnostics, but is not an authorization
        # token.  A random component prevents job enumeration.
        job_id = f"wr-{uuid.uuid4().hex}"
        _research_jobs[job_id] = {
            "done": False, "created": now, "results": [], "answer": "",
            "owner": _valid_session_id(owner),
        }
    try:
        _research_queue.put_nowait((job_id, query))
    except Full:
        with _research_lock:
            _research_jobs.pop(job_id, None)
        return ""
    return job_id


def _research_job_status(job_id: str, owner: str = "") -> dict | None:
    with _research_lock:
        _prune_research_jobs(time.monotonic())
        job = _research_jobs.get(job_id)
        if job is None:
            return None
        expected = job.get("owner", "")
        actual = _valid_session_id(owner)
        if expected and expected != actual:
            return None
        return dict(job)


_research_thread = threading.Thread(
    target=_research_worker, name="birdil-web-research", daemon=True)
_research_thread.start()

# Inline static assets keep the project dependency-free and make the web app
# installable without a separate frontend build step.
ICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">
<defs><linearGradient id="g" x1="0" x2="1" y1="0" y2="1"><stop stop-color="#38bdf8"/><stop offset="1" stop-color="#6366f1"/></linearGradient></defs>
<rect width="512" height="512" rx="112" fill="#0f172a"/>
<path fill="url(#g)" d="M102 282c0-105 75-190 168-190 65 0 119 39 145 95-20-8-42-12-65-12-72 0-130 48-130 108 0 49 38 91 89 104-12 5-25 7-39 7-93 0-168-50-168-112z"/>
<circle cx="342" cy="188" r="13" fill="#fff"/><circle cx="346" cy="187" r="5" fill="#0f172a"/>
<path fill="#f59e0b" d="M397 194l62 19-58 20z"/>
<path fill="#22c55e" d="M168 361c36 30 82 47 132 47 31 0 60-6 86-18-31 43-82 71-140 71-62 0-117-31-147-78z" opacity=".9"/>
</svg>"""
MANIFEST = """{
  "name": "birdil — Soru Asistanı",
  "short_name": "birdil",
  "description": "Türkçe ve İngilizce soruları evet, hayır veya bilmiyorum olarak sınıflandırır.",
  "start_url": "/",
  "scope": "/",
  "display": "standalone",
  "background_color": "#0f172a",
  "theme_color": "#0ea5e9",
  "lang": "tr",
  "icons": [
    {"src": "/icon.svg", "sizes": "any", "type": "image/svg+xml", "purpose": "any maskable"}
  ]
}"""
SERVICE_WORKER = """const CACHE = "birdil-shell-v7";
const ASSETS = ["/", "/offline", "/manifest.webmanifest", "/icon.svg"];
self.addEventListener("install", event => {
  event.waitUntil(caches.open(CACHE).then(cache => cache.addAll(ASSETS)).then(() => self.skipWaiting()));
});
self.addEventListener("activate", event => {
  event.waitUntil(
    caches.keys()
      .then(keys => Promise.all(keys.filter(k => k !== CACHE).map(k => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});
self.addEventListener("fetch", event => {
  if (event.request.method !== "GET") return;
  // Navigations: network first, fall back to the cached shell or offline page.
  if (event.request.mode === "navigate") {
    event.respondWith(
      fetch(event.request).catch(() =>
        caches.match("/").then(hit => hit || caches.match("/offline")))
    );
    return;
  }
  // Static assets: stale-while-revalidate.
  event.respondWith(
    caches.match(event.request).then(cached => {
      const fetched = fetch(event.request).then(response => {
        if (response && response.ok) {
          const copy = response.clone();
          caches.open(CACHE).then(cache => cache.put(event.request, copy));
        }
        return response;
      }).catch(() => cached);
      return cached || fetched;
    })
  );
});
"""

OFFLINE_HTML = """<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>birdil — Çevrimdışı</title>
<style>
  body { margin:0; min-height:100vh; display:flex; align-items:center;
         justify-content:center; color:#262b38; isolation:isolate;
         background:#f2f5fa;
         font-family:ui-sans-serif,system-ui,sans-serif; text-align:center; }
  body::before { content:""; position:fixed; inset:0; z-index:-1; pointer-events:none;
    background-image:
      radial-gradient(circle at 17% 24%, rgba(56,189,248,.32) 0 1.5px, transparent 2px),
      radial-gradient(circle at 38% 71%, rgba(99,102,241,.28) 0 1px, transparent 1.8px),
      radial-gradient(circle at 62% 19%, rgba(56,189,248,.28) 0 2px, transparent 2.6px),
      radial-gradient(circle at 84% 64%, rgba(99,102,241,.30) 0 1.2px, transparent 2px),
      radial-gradient(circle at 91% 31%, rgba(56,189,248,.26) 0 1.6px, transparent 2.2px),
      radial-gradient(ellipse 70% 55% at 12% 8%, rgba(56,189,248,.16), transparent 70%),
      radial-gradient(ellipse 65% 60% at 88% 22%, rgba(129,140,248,.16), transparent 70%),
      linear-gradient(145deg, rgba(255,255,255,.55), rgba(226,234,248,.35)); }
  .card { max-width:26rem; padding:2rem; }
  h1 { font-size:1.25rem; margin:0 0 .5rem; }
  p { color:#50586a; margin:0 0 1.25rem; }
  button { padding:.6rem 1.25rem; border:0; border-radius:.6rem;
           background:#2c3548; color:#f5f7fb; font-size:.9rem; cursor:pointer; }
</style>
</head>
<body>
<div class="card">
  <h1>Çevrimdışısınız</h1>
  <p>birdil yanıtları için internet bağlantısı gerekir. Bağlantı gelince tekrar deneyin.</p>
  <button onclick="location.reload()">Tekrar dene</button>
</div>
</body>
</html>
"""

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<meta name="theme-color" content="#fafafa" />
<meta name="description" content="birdil soru sınıflandırma asistanı" />
<link rel="manifest" href="/manifest.webmanifest" />
<link rel="icon" href="/icon.svg" type="image/svg+xml" />
<link rel="apple-touch-icon" href="/icon.svg" />
<title>birdil</title>
<style>
  :root {
    --bg: #f2f5fa;
    --surface: rgba(255, 255, 255, 0.88);
    --surface-2: #eef1f7;
    --border: #dfe4ee;
    --border-strong: #cbd3e1;
    --text: #262b38;
    --text-2: #50586a;
    --muted: #727b8e;
    --user-bg: #2c3548;
    --user-text: #f5f7fb;
    --yes: #15803d;
    --yes-bg: #f0fdf4;
    --yes-bar: #22c55e;
    --no: #b91c1c;
    --no-bg: #fef2f2;
    --no-bar: #ef4444;
    --unsure: #a16207;
    --unsure-bg: #fefce8;
    --unsure-bar: #eab308;
    --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.04);
    --shadow-md: 0 4px 16px rgba(0, 0, 0, 0.06), 0 1px 2px rgba(0, 0, 0, 0.04);
  }
  [data-theme="dark"] {
    --bg: #1b2030;
    --surface: rgba(38, 45, 62, 0.86);
    --surface-2: #2b3346;
    --border: #3a4358;
    --border-strong: #525d75;
    --text: #e6e9f2;
    --text-2: #aab4c8;
    --muted: #8893ab;
    --user-bg: #dfe5f2;
    --user-text: #1b2030;
    --yes: #4ade80;
    --yes-bg: rgba(34, 197, 94, 0.12);
    --yes-bar: #22c55e;
    --no: #f87171;
    --no-bg: rgba(239, 68, 68, 0.12);
    --no-bar: #ef4444;
    --unsure: #facc15;
    --unsure-bg: rgba(234, 179, 8, 0.12);
    --unsure-bar: #eab308;
    --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.3);
    --shadow-md: 0 4px 16px rgba(0, 0, 0, 0.45);
  }

  * { box-sizing: border-box; }

  /* İnce, tema uyumlu kaydırma çubuğu */
  :root {
    --scroll-thumb: rgba(100, 116, 139, 0.42);
    --scroll-thumb-hover: rgba(71, 85, 105, 0.65);
    --scroll-track: rgba(148, 163, 184, 0.12);
  }
  [data-theme="dark"] {
    --scroll-thumb: rgba(148, 163, 184, 0.42);
    --scroll-thumb-hover: rgba(186, 199, 220, 0.68);
    --scroll-track: rgba(148, 163, 184, 0.10);
  }
  @supports (-moz-appearance: none) {
    * {
      scrollbar-width: thin;
      scrollbar-color: var(--scroll-thumb) var(--scroll-track);
    }
  }
  ::-webkit-scrollbar { width: 8px; height: 8px; }
  ::-webkit-scrollbar-track { background: var(--scroll-track); }
  ::-webkit-scrollbar-thumb {
    background: var(--scroll-thumb);
    border: 1px solid transparent;
    border-radius: 999px;
    background-clip: padding-box;
    transition: background 140ms ease;
  }
  ::-webkit-scrollbar-thumb:hover { background: var(--scroll-thumb-hover); background-clip: padding-box; }
  ::-webkit-scrollbar-thumb:active { background: var(--border-strong); background-clip: padding-box; }
  ::-webkit-scrollbar-corner { background: transparent; }

  html, body { height: 100%; }
  body {
    margin: 0;
    font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    -webkit-font-smoothing: antialiased;
    display: flex;
    flex-direction: column;
    overflow: hidden;
    isolation: isolate;
  }

  /* Yumuşak gradient dolgu + rasgele dağılmış noktalar */
  body::before {
    content: "";
    position: fixed;
    inset: 0;
    z-index: -1;
    pointer-events: none;
    background-image:
      radial-gradient(circle at 12% 18%, rgba(56, 189, 248, 0.35) 0 1.5px, transparent 2px),
      radial-gradient(circle at 27% 62%, rgba(99, 102, 241, 0.30) 0 1px, transparent 1.8px),
      radial-gradient(circle at 41% 11%, rgba(56, 189, 248, 0.28) 0 2px, transparent 2.6px),
      radial-gradient(circle at 58% 74%, rgba(99, 102, 241, 0.26) 0 1.2px, transparent 2px),
      radial-gradient(circle at 73% 28%, rgba(56, 189, 248, 0.32) 0 1.6px, transparent 2.2px),
      radial-gradient(circle at 86% 59%, rgba(99, 102, 241, 0.28) 0 2px, transparent 2.8px),
      radial-gradient(circle at 93% 14%, rgba(56, 189, 248, 0.24) 0 1px, transparent 1.8px),
      radial-gradient(circle at 8% 83%, rgba(99, 102, 241, 0.26) 0 1.4px, transparent 2px),
      radial-gradient(circle at 34% 89%, rgba(56, 189, 248, 0.24) 0 1px, transparent 1.8px),
      radial-gradient(circle at 64% 44%, rgba(99, 102, 241, 0.22) 0 1.8px, transparent 2.4px),
      radial-gradient(circle at 79% 91%, rgba(56, 189, 248, 0.28) 0 1.2px, transparent 2px),
      radial-gradient(circle at 19% 41%, rgba(99, 102, 241, 0.22) 0 1px, transparent 1.8px),
      radial-gradient(circle at 48% 33%, rgba(56, 189, 248, 0.20) 0 1.3px, transparent 2px),
      radial-gradient(circle at 89% 78%, rgba(99, 102, 241, 0.24) 0 1px, transparent 1.8px),
      radial-gradient(ellipse 70% 55% at 12% 8%, rgba(56, 189, 248, 0.16), transparent 70%),
      radial-gradient(ellipse 65% 60% at 88% 22%, rgba(129, 140, 248, 0.16), transparent 70%),
      radial-gradient(ellipse 80% 60% at 50% 100%, rgba(165, 180, 252, 0.14), transparent 70%),
      linear-gradient(145deg, rgba(255, 255, 255, 0.55), rgba(226, 234, 248, 0.35));
    background-attachment: fixed;
  }
  [data-theme="dark"] body::before {
    background-image:
      radial-gradient(circle at 12% 18%, rgba(125, 211, 252, 0.45) 0 1.5px, transparent 2px),
      radial-gradient(circle at 27% 62%, rgba(165, 180, 252, 0.40) 0 1px, transparent 1.8px),
      radial-gradient(circle at 41% 11%, rgba(125, 211, 252, 0.40) 0 2px, transparent 2.6px),
      radial-gradient(circle at 58% 74%, rgba(165, 180, 252, 0.38) 0 1.2px, transparent 2px),
      radial-gradient(circle at 73% 28%, rgba(125, 211, 252, 0.42) 0 1.6px, transparent 2.2px),
      radial-gradient(circle at 86% 59%, rgba(165, 180, 252, 0.40) 0 2px, transparent 2.8px),
      radial-gradient(circle at 93% 14%, rgba(125, 211, 252, 0.34) 0 1px, transparent 1.8px),
      radial-gradient(circle at 8% 83%, rgba(165, 180, 252, 0.36) 0 1.4px, transparent 2px),
      radial-gradient(circle at 34% 89%, rgba(125, 211, 252, 0.34) 0 1px, transparent 1.8px),
      radial-gradient(circle at 64% 44%, rgba(165, 180, 252, 0.32) 0 1.8px, transparent 2.4px),
      radial-gradient(circle at 79% 91%, rgba(125, 211, 252, 0.38) 0 1.2px, transparent 2px),
      radial-gradient(circle at 19% 41%, rgba(165, 180, 252, 0.32) 0 1px, transparent 1.8px),
      radial-gradient(circle at 48% 33%, rgba(125, 211, 252, 0.30) 0 1.3px, transparent 2px),
      radial-gradient(circle at 89% 78%, rgba(165, 180, 252, 0.34) 0 1px, transparent 1.8px),
      radial-gradient(ellipse 70% 55% at 12% 8%, rgba(56, 189, 248, 0.14), transparent 70%),
      radial-gradient(ellipse 65% 60% at 88% 22%, rgba(99, 102, 241, 0.16), transparent 70%),
      radial-gradient(ellipse 80% 60% at 50% 100%, rgba(79, 70, 229, 0.14), transparent 70%),
      linear-gradient(145deg, rgba(38, 45, 62, 0.45), rgba(27, 32, 48, 0.55));
  }

  /* Header */
  header {
    height: 52px;
    flex-shrink: 0;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 20px;
    background: var(--surface);
    border-bottom: 1px solid var(--border);
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
    cursor: pointer;
  }
  .brand:hover .brand-name { text-decoration: underline; }
  .brand-name {
    font-size: 15px;
    font-weight: 600;
    letter-spacing: -0.02em;
  }
  .brand-sep {
    color: var(--border-strong);
    font-size: 14px;
  }
  .brand-meta {
    font-size: 12px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }
  .header-actions {
    display: flex;
    align-items: center;
    gap: 6px;
  }

  /* Buttons */
  .btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 6px;
    height: 32px;
    padding: 0 12px;
    border-radius: 7px;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--text);
    font-size: 12.5px;
    font-weight: 500;
    cursor: pointer;
    transition: background 120ms ease, border-color 120ms ease, color 120ms ease;
    box-shadow: var(--shadow-sm);
  }
  .btn:hover {
    background: var(--surface-2);
    border-color: var(--border-strong);
  }
  .btn-ghost {
    border-color: transparent;
    background: transparent;
    box-shadow: none;
    color: var(--text-2);
  }
  .btn-ghost:hover {
    background: var(--surface-2);
    color: var(--text);
    border-color: transparent;
  }
  .btn-icon {
    width: 32px;
    padding: 0;
  }
  .btn-primary {
    background: var(--text);
    color: var(--bg);
    border-color: var(--text);
    box-shadow: none;
  }
  .btn-primary:hover {
    opacity: 0.88;
    background: var(--text);
    border-color: var(--text);
  }

  /* Layout */
  .shell {
    flex: 1;
    display: flex;
    min-height: 0;
    overflow: hidden;
  }
  .chat-col {
    flex: 1;
    display: flex;
    flex-direction: column;
    min-width: 0;
    min-height: 0;
    position: relative;
  }
  #messages {
    flex: 1;
    overflow-y: auto;
    scrollbar-gutter: stable;
    overscroll-behavior: contain;
    scroll-behavior: smooth;
    padding: 32px 20px 24px;
  }
  .stream {
    max-width: 720px;
    margin: 0 auto;
    display: flex;
    flex-direction: column;
    gap: 20px;
  }

  /* Empty state */
  .empty {
    max-width: 520px;
    margin: 12vh auto 0;
    text-align: center;
  }
  .empty h2 {
    margin: 0 0 8px;
    font-size: 20px;
    font-weight: 600;
    letter-spacing: -0.025em;
  }
  .empty p {
    margin: 0 0 24px;
    font-size: 13.5px;
    color: var(--muted);
    line-height: 1.5;
  }
  .chips {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 8px;
  }
  .capabilities {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 8px;
    margin: 0 0 18px;
    text-align: left;
  }
  .capability-card {
    padding: 11px 12px;
    border: 1px solid var(--border);
    border-radius: 10px;
    background: var(--surface);
    box-shadow: var(--shadow-sm);
    cursor: pointer;
    transition: border-color 120ms ease, background 120ms ease, transform 120ms ease;
  }
  .capability-card:hover {
    border-color: var(--border-strong);
    background: var(--surface-2);
    transform: translateY(-1px);
  }
  .capability-card strong {
    display: block;
    margin-bottom: 3px;
    font-size: 12.5px;
    color: var(--text);
  }
  .capability-title {
    grid-column: 1 / -1;
    margin-bottom: -2px;
    font-size: 12px;
    font-weight: 600;
    color: var(--text-2);
  }
  .capability-card span {
    display: block;
    font-size: 11.5px;
    line-height: 1.4;
    color: var(--muted);
  }
  .chip {
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--text-2);
    border-radius: 999px;
    padding: 6px 13px;
    font-size: 12.5px;
    cursor: pointer;
    transition: border-color 120ms ease, color 120ms ease, background 120ms ease;
    box-shadow: var(--shadow-sm);
  }
  .chip:hover {
    border-color: var(--border-strong);
    color: var(--text);
    background: var(--surface-2);
  }

  /* Messages */
  .msg-row {
    display: flex;
    width: 100%;
  }
  .msg-row.user { justify-content: flex-end; align-items: center; }
  .msg-row.bot { justify-content: flex-start; }
  .msg-row.user .copy-btn { margin-left: 0; }

  .loading-indicator {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 8px 12px;
    font-size: 12px;
    color: var(--muted);
  }
  .loading-indicator .spinner {
    width: 14px;
    height: 14px;
    border: 2px solid var(--border);
    border-top-color: var(--text-2);
    border-radius: 50%;
    animation: spin 0.8s linear infinite;
  }
  @keyframes spin {
    to { transform: rotate(360deg); }
  }
  .loading-indicator .dots {
    display: inline-flex;
    gap: 1px;
  }
  .loading-indicator .dots span {
    animation: blink 1.2s infinite ease-in-out;
  }
  .loading-indicator .dots span:nth-child(2) { animation-delay: 0.2s; }
  .loading-indicator .dots span:nth-child(3) { animation-delay: 0.4s; }
  @keyframes blink {
    0%, 80%, 100% { opacity: 0.2; }
    40% { opacity: 1; }
  }

  .bubble-user {
    max-width: 78%;
    padding: 9px 14px;
    border-radius: 16px 16px 4px 16px;
    background: var(--user-bg);
    color: var(--user-text);
    font-size: 14px;
    line-height: 1.5;
    word-break: break-word;
  }

  .answer {
    width: 100%;
    max-width: 540px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .answer-head {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }
  .answer-main {
    font-size: 19px;
    font-weight: 650;
    letter-spacing: -0.02em;
    line-height: 1.3;
    color: var(--text);
  }
  .answer-main.verdict-text-0 { color: var(--yes); }
  .answer-main.verdict-text-1 { color: var(--no); }
  .answer-main.verdict-text-2 { color: var(--unsure); }
  .answer-copyable { cursor: copy; }
  .answer-copyable:hover { text-decoration: underline; text-decoration-style: dotted; }
  .answer-copyable.copied { color: var(--yes) !important; }
  .answer-note {
    font-size: 12px;
    line-height: 1.4;
    color: var(--muted);
  }
  .answer-note.warn { color: var(--unsure); }
  .answer-details {
    border-top: 1px solid var(--border);
    padding-top: 7px;
  }
  .answer-details > summary {
    cursor: pointer;
    font-size: 12px;
    color: var(--muted);
    user-select: none;
    list-style: none;
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }
  .answer-details > summary::-webkit-details-marker { display: none; }
  .answer-details > summary::before {
    content: "▸";
    font-size: 10px;
    transition: transform 120ms ease;
  }
  .answer-details[open] > summary::before { transform: rotate(90deg); }
  .answer-details > summary:hover { color: var(--text-2); }
  .answer-details-body {
    display: flex;
    flex-direction: column;
    gap: 6px;
    margin-top: 8px;
  }
  .verdict {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-size: 13.5px;
    font-weight: 600;
    padding: 3px 10px 3px 8px;
    border-radius: 6px;
  }
  .verdict .dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
  }
  .verdict-0 { color: var(--yes); background: var(--yes-bg); }
  .verdict-0 .dot { background: var(--yes-bar); }
  .verdict-1 { color: var(--no); background: var(--no-bg); }
  .verdict-1 .dot { background: var(--no-bar); }
  .verdict-2 { color: var(--unsure); background: var(--unsure-bg); }
  .verdict-2 .dot { background: var(--unsure-bar); }

  .meta {
    font-size: 12px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }
  .answer-text {
    font-size: 14px;
    font-weight: 600;
    color: var(--text);
    line-height: 1.45;
  }
  .copy-btn {
    margin-left: auto;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 26px;
    height: 26px;
    border: none;
    border-radius: 6px;
    background: transparent;
    color: var(--muted);
    cursor: pointer;
    padding: 0;
    flex-shrink: 0;
  }
  .copy-btn:hover { background: var(--surface-2); color: var(--text); }
  .copy-btn svg { width: 14px; height: 14px; }
  .copy-btn.copied { color: var(--yes); }
  .warn {
    font-size: 12px;
    color: var(--unsure);
  }

  .web-results {
    display: flex;
    flex-direction: column;
    gap: 6px;
    border-top: 1px solid var(--border);
    padding-top: 7px;
  }
  .web-results > summary {
    cursor: pointer;
    font-size: 12px;
    color: var(--muted);
    user-select: none;
    list-style: none;
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }
  .web-results > summary::-webkit-details-marker { display: none; }
  .web-results > summary::before {
    content: "▸";
    font-size: 10px;
    transition: transform 120ms ease;
  }
  .web-results[open] > summary::before { transform: rotate(90deg); }
  .web-results > summary:hover { color: var(--text-2); }
  .web-results-body {
    display: flex;
    flex-direction: column;
    gap: 6px;
    margin-top: 8px;
  }
  .web-results .wr-title {
    font-size: 12.5px;
    font-weight: 600;
    color: var(--text);
    text-decoration: none;
    line-height: 1.35;
  }
  .web-results .wr-title:hover { text-decoration: underline; }
  .web-results .wr-snippet {
    font-size: 12px;
    color: var(--muted);
    line-height: 1.4;
  }
  .web-results .wr-url {
    font-size: 11px;
    color: var(--muted);
    word-break: break-all;
  }

  .dist {
    display: flex;
    flex-direction: row;
    flex-wrap: wrap;
    gap: 6px 14px;
    padding: 6px 10px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
  }
  .bar-row {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    font-size: 11px;
    color: var(--text-2);
    font-variant-numeric: tabular-nums;
  }
  .bar-row .pct { color: var(--muted); }
  .bar-row::after { content: "·"; color: var(--border-strong); margin-left: 8px; }
  .bar-row:last-child::after { content: ""; margin-left: 0; }
  .bar-track { display: none; }
  .bar-track {
    height: 4px;
    background: var(--surface-2);
    border-radius: 999px;
    overflow: hidden;
  }
  .bar-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 220ms ease;
  }
  .bar-0 { background: var(--yes-bar); }
  .bar-1 { background: var(--no-bar); }
  .bar-2 { background: var(--unsure-bar); }

  /* Composer */
  .composer-wrap {
    flex-shrink: 0;
    padding: 12px 20px 18px;
    background: linear-gradient(to top, var(--bg) 55%, transparent);
  }
  form#chatForm {
    max-width: 720px;
    margin: 0 auto;
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 6px 6px 6px 14px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    box-shadow: var(--shadow-md);
    transition: border-color 120ms ease;
  }
  form#chatForm:focus-within {
    border-color: var(--border-strong);
  }
  form#chatForm input {
    flex: 1;
    border: none;
    background: transparent;
    color: var(--text);
    font-size: 14px;
    line-height: 1.5;
    outline: none;
    padding: 6px 0;
  }
  form#chatForm input::placeholder {
    color: var(--muted);
  }
  .composer-note {
    max-width: 720px;
    margin: 8px auto 0;
    text-align: center;
    font-size: 11.5px;
    color: var(--muted);
    line-height: 1.4;
  }
  .send-btn {
    width: 34px;
    height: 34px;
    border-radius: 8px;
    border: none;
    background: var(--text);
    color: var(--bg);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    flex-shrink: 0;
    transition: opacity 120ms ease;
  }
  .send-btn:hover { opacity: 0.85; }
  .send-btn:disabled { opacity: 0.35; cursor: not-allowed; }

  /* Settings inspector */
  aside {
    width: 280px;
    flex-shrink: 0;
    background: var(--surface);
    border-left: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    overflow-y: auto;
    scrollbar-gutter: stable;
    overscroll-behavior: contain;
  }
  aside.hidden {
    display: none;
  }
  aside {
    transition: opacity 180ms ease, transform 180ms ease, visibility 180ms;
  }
  .msg-row, .web-results, .answer-details {
    animation: fade-in 220ms ease both;
  }
  .loading-row.fade-out { animation: fade-out 180ms ease forwards; }
  @keyframes fade-in { from { opacity: 0; transform: translateY(5px); } to { opacity: 1; transform: translateY(0); } }
  @keyframes fade-out { to { opacity: 0; transform: translateY(-4px); } }
  .aside-head {
    padding: 16px 18px 12px;
    border-bottom: 1px solid var(--border);
  }
  .aside-head h2 {
    margin: 0;
    font-size: 13px;
    font-weight: 600;
    letter-spacing: -0.01em;
    color: var(--text);
  }
  .aside-body {
    padding: 16px 18px;
    display: flex;
    flex-direction: column;
    gap: 18px;
    flex: 1;
  }
  .field {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .field-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }
  .field label {
    font-size: 12.5px;
    font-weight: 500;
    color: var(--text-2);
  }
  .val-pill {
    font-size: 11.5px;
    font-variant-numeric: tabular-nums;
    color: var(--text);
    background: var(--surface-2);
    border: 1px solid var(--border);
    padding: 1px 7px;
    border-radius: 5px;
  }

  /* Custom switch */
  .switch {
    position: relative;
    display: inline-block;
    width: 34px;
    height: 19px;
    flex-shrink: 0;
  }
  .switch input { opacity: 0; width: 0; height: 0; }
  .slider {
    position: absolute;
    inset: 0;
    background: var(--border-strong);
    border-radius: 999px;
    cursor: pointer;
    transition: background 150ms ease;
  }
  .slider::before {
    content: "";
    position: absolute;
    width: 15px;
    height: 15px;
    left: 2px;
    top: 2px;
    background: var(--surface);
    border-radius: 50%;
    transition: transform 150ms ease;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.15);
  }
  .switch input:checked + .slider { background: var(--text); }
  .switch input:checked + .slider::before { transform: translateX(15px); }

  input[type="range"] {
    width: 100%;
    height: 4px;
    accent-color: var(--text);
    cursor: pointer;
  }
  select, input[type="number"] {
    width: 100%;
    height: 34px;
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 0 10px;
    font-size: 13px;
    outline: none;
  }
  select:focus, input[type="number"]:focus {
    border-color: var(--border-strong);
  }
  .aside-foot {
    padding: 14px 18px 18px;
    border-top: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  #statusMsg {
    font-size: 12px;
    color: var(--yes);
    text-align: center;
    min-height: 16px;
  }

  @media (max-width: 780px) {
    .shell { position: relative; }
    aside {
      position: absolute;
      top: 0;
      right: 0;
      bottom: 0;
      z-index: 20;
      box-shadow: -8px 0 24px rgba(0, 0, 0, 0.12);
    }
    .bubble-user { max-width: 88%; }
    .brand-sep, .brand-meta { display: none; }
    .capabilities { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
  <header>
    <div class="brand" onclick="location.reload()">
      <span class="brand-name">birdil</span>
      <span class="brand-sep">/</span>
      <span class="brand-meta" id="brandSlogan">Küçük ama net bir soru modeli</span>
    </div>
    <div class="header-actions">
      <button class="btn" id="installBtn" type="button" hidden>
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
        <span id="installBtnText">Yükle</span>
      </button>
      <button class="btn btn-ghost btn-icon" id="themeBtn" type="button" title="Tema" aria-label="Tema">
        <svg id="themeIcon" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>
      </button>
      <button class="btn btn-ghost" id="resetBtn" type="button">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/></svg>
        <span id="resetBtnText">Temizle</span>
      </button>
      <button class="btn btn-icon" id="toggleSettingsBtn" type="button" title="Ayarlar" aria-label="Ayarlar">
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>
      </button>
    </div>
  </header>

  <div class="shell">
    <section class="chat-col">
      <div id="messages">
        <div class="stream" id="stream"></div>
      </div>
      <div class="composer-wrap">
        <form id="chatForm">
          <input id="questionInput" type="text" placeholder="Bir soru yazın..." autocomplete="off" />
          <button class="send-btn" type="submit" id="sendBtn" aria-label="Gönder">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12h14"/><path d="m12 5 7 7-7 7"/></svg>
          </button>
        </form>
        <div class="composer-note" id="composerNote"></div>
      </div>
    </section>

    <aside id="settingsPanel" class="hidden">
      <div class="aside-head">
        <h2 id="settingsTitle">Ayarlar</h2>
      </div>
      <div class="aside-body">
        <div class="field">
          <div class="field-row">
            <label for="forcePrediction" id="lblForcePrediction">AI tahminini zorla</label>
            <label class="switch">
              <input id="forcePrediction" type="checkbox" />
              <span class="slider"></span>
            </label>
          </div>
        </div>
        <div class="field">
          <div class="field-row">
            <label for="persistentMemory" id="lblPersistentMemory">Kalıcı hafıza</label>
            <label class="switch">
              <input id="persistentMemory" type="checkbox" />
              <span class="slider"></span>
            </label>
          </div>
        </div>
        <div class="field">
          <div class="field-row">
            <label for="webResearch" id="lblWebResearch">Web araştırma</label>
            <label class="switch">
              <input id="webResearch" type="checkbox" />
              <span class="slider"></span>
            </label>
          </div>
        </div>
        <div class="field">
          <div class="field-row">
            <label for="autoCopy" id="lblAutoCopy">Otomatik kopyala</label>
            <label class="switch">
              <input id="autoCopy" type="checkbox" />
              <span class="slider"></span>
            </label>
          </div>
        </div>
        <div class="field">
          <div class="field-row">
            <label for="minConf" id="lblMinConf">Min. güven eşiği</label>
            <span class="val-pill" id="minConfVal">0.30</span>
          </div>
          <input id="minConf" type="range" min="0" max="1" step="0.05" />
        </div>
        <div class="field">
          <label for="maxMem" id="lblMaxMem">Saklanacak son mesaj sayısı</label>
          <input id="maxMem" type="number" min="1" max="100" />
        </div>
        <div class="field">
          <label for="langSel" id="lblLang">Dil</label>
          <select id="langSel">
            <option value="tr">Türkçe</option>
            <option value="en">English</option>
          </select>
        </div>
        <div class="field">
          <label for="deviceSel" id="lblDevice">Cihaz</label>
          <select id="deviceSel">
            <option value="auto">auto</option>
            <option value="cpu">cpu</option>
            <option value="cuda">cuda</option>
            <option value="gpu">gpu</option>
          </select>
        </div>
        <div class="field">
          <div class="field-row">
            <label id="lblVersion">Sürüm</label>
            <span class="val-pill" id="versionVal">—</span>
          </div>
        </div>
      </div>
      <div class="aside-foot">
        <button class="btn btn-primary" id="saveSettingsBtn" type="button">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M19 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11l5 5v11a2 2 0 0 1-2 2z"/><polyline points="17 21 17 13 7 13 7 21"/><polyline points="7 3 7 8 15 8"/></svg>
          <span id="saveBtnText">Kaydet</span>
        </button>
        <div id="statusMsg"></div>
      </div>
    </aside>
  </div>

<script>
const I18N = {
  tr: {
    install: "Yükle",
    slogan: "Küçük ama net bir soru modeli",
    reset: "Temizle",
    placeholder: "Türkçe veya İngilizce bir soru yazın...",
    emptyTitle: "Nasıl yardımcı olabilirim?",
    emptyDesc: "Evet, hayır veya bilmiyorum olarak sınıflandırmak için bir soru yazın. Ayrıca matematiksel hesaplamalar ve birim dönüşümleri de yapabilirsiniz.",
    capabilitiesTitle: "AI ile neler yapabilirsin?",
    capabilities: [
      ["Mantık ve karar", "Bir soruyu evet, hayır veya belirsiz olarak değerlendirir.", "Yağmur yağıyorsa piknik yapılır mı?"],
      ["Matematik", "Denklem, yüzde ve temel hesaplamaları adım adım çözer.", "2x + 3 = 7"],
      ["Karşılaştırma", "İki durumu verilen bilgilere göre karşılaştırır.", "Hangisi daha hızlı: tren mi, bisiklet mi?"],
      ["Dil ve metin", "Kısa metinleri analiz eder, kelime ve harf bilgilerini bulur.", "Bu cümlede kaç kelime var?"]
    ],
    chips: [
      "Hava güzel mi?", "Telefonun yok mu?", "2+2 = 4 midir?", "2x + 3 = 7", "What time is it?",
      "x^2 - 5x + 6 = 0", "150'nin yüzde 20'si?", "Is the server still down?", "Saat kaç?", "cos(0) = 0 mi"
    ],
    memoryEmpty: "Hafıza boş.",
    memoryTitle: "Son konuşmalar:",
    helpTitle: "Komutlar:",
    statusTitle: "birdil durumu:",
    commandHelp: "/help yardımı gösterir; /status model durumunu; /memory son konuşmaları; /reset hafızayı temizler; /settings ayarları açar ve /settings <no> <değer> ayarı değiştirir; /copy answer|question|both panoya kopyalar.",
    statusDevice: "Cihaz",
    statusVersion: "Sürüm",
    statusModel: "Model",
    statusMemory: "Hafıza",
    statusTokenizer: "Tokenizer uzunluğu",
    commandError: "Bilinmeyen komut. Komutları görmek için /help yazın.",
    settings: "Ayarlar",
    showDist: "Olasılık dağılımı",
    forcePrediction: "AI tahminini zorla",
    persistentMemory: "Kalıcı hafıza",
    webResearch: "Web araştırma",
    autoCopy: "Otomatik kopyala",
    device: "Cihaz",
    webResults: "Web araştırma sonuçları",
    webNoResults: "Web araması sonuç bulamadı.",
    details: "Ayrıntılar",
    thinking: "Düşünüyor",
    uncertainty: "Belirsizlik",
    questionType: "Soru türü",
    mathAnswer: "Matematik cevabı",
    resultAnswer: "Yanıt",
    copyTitle: "Kopyala",
    copyQuestion: "Soru",
    copyAnswer: "Cevap",
    clipboardOk: "Panoya kopyalandı.",
    clipboardFail: "Pano kullanılamıyor veya kopyalanacak metin yok.",
    copyUsage: "Kullanım: /copy answer|question|both",
    invalidSetting: "Geçersiz ayar numarası.",
    invalidValue: "Geçersiz değer.",
    invalidLanguage: "Geçersiz dil. Kullan: tr veya en",
    invalidDevice: "Cihaz auto, cpu, gpu veya cuda olmalı.",
    confidenceRange: "Güven 0 ile 1 arasında olmalı.",
    memoryMin: "Hafıza boyutu en az 1 olmalı.",
    boolError: "Değer true veya false olmalı.",
    settingShowDist: "Olasılık dağılımı",
    settingMinConf: "Minimum güven",
    settingMaxMemory: "Hafıza boyutu",
    settingLanguage: "Dil",
    settingDevice: "Cihaz",
    settingForcePrediction: "Zorunlu AI tahmini",
    settingWebResearch: "Web araştırma",
    settingAutoCopy: "Cevabı otomatik kopyala",
    settingPersistentMemory: "Kalıcı hafıza",
    minConf: "Min. güven eşiği",
    maxMem: "Saklanacak son mesaj sayısı",
    lang: "Dil",
    version: "Sürüm",
    disclaimer: "Bilgiler hatalı olabilir; yanıtlar yalnızca tahmin amaçlıdır.",
    save: "Kaydet",
    saved: "Kaydedildi",
    cleared: "Hafıza temizlendi",
    conf: "güven",
    copy: "Kopyala",
    copied: "Kopyalandı",
    wordCount: "Kelime bilgisi",
    lowConf: "Düşük güven (eşik altı)",
    forced: "AI tahmini zorlandı",
    estimate: "Hesaplanan sonuç",
    calculation: "Hesaplama / karşılaştırma",
    yesNo: "Evet / Hayır cevabı",
    letterCount: "Harf sayısı",
    countedLetters: "Sayılan harfler",
    requestedPosition: "İstenen sıra",
    valueDetails: "Değerler",
    vowels: "Sesli harf",
    consonants: "Ünsüz harf",
    "sesli harf": "Sesli harf",
    "ünsüz harf": "Ünsüz harf",
    harf: "Harf",
    offline: "Çevrimdışısınız — yanıtlar için bağlantı gerekli."
  },
  en: {
    install: "Install",
    slogan: "A small, sharp question model",
    reset: "Clear",
    placeholder: "Ask a Turkish or English question...",
    emptyTitle: "What would you like to ask?",
    emptyDesc: "Enter a question to classify it as yes, no, or unsure. You can also do math calculations and unit conversions.",
    capabilitiesTitle: "What can AI help you think through?",
    capabilities: [
      ["Logic and decisions", "Evaluates a question as yes, no, or unsure.", "If it rains, should we have a picnic?"],
      ["Math", "Solves equations, percentages, and basic calculations.", "2x + 3 = 7"],
      ["Comparisons", "Compares two situations using the information provided.", "Which is faster: a train or a bicycle?"],
      ["Language and text", "Analyzes short text and counts words or letters.", "How many words are in this sentence?"]
    ],
    chips: [
      "Is the weather nice?", "Do you not have a phone?", "Is 2+2 equal to 4?", "What is 20 percent of 150?", "Saat kaç?",
      "x^2 - 5x + 6 = 0", "2 km kaç metre?", "Is the meeting still on?", "What time is it?", "cos(0) = 0?"
    ],
    memoryEmpty: "Memory is empty.",
    memoryTitle: "Recent conversations:",
    helpTitle: "Commands:",
    statusTitle: "birdil status:",
    commandHelp: "/help shows commands; /status shows model status; /memory shows recent conversations; /reset clears memory; /settings opens settings and /settings <no> <value> changes a setting; /copy answer|question|both copies to clipboard.",
    statusDevice: "Device",
    statusVersion: "Version",
    statusModel: "Model",
    statusMemory: "Memory",
    statusTokenizer: "Tokenizer length",
    commandError: "Unknown command. Type /help to see commands.",
    settings: "Settings",
    showDist: "Show distribution",
    forcePrediction: "Force AI prediction",
    persistentMemory: "Persistent memory",
    webResearch: "Web research (when unsure)",
    autoCopy: "Auto-copy",
    device: "Device",
    webResults: "Web research results",
    webNoResults: "Web search returned no results.",
    details: "Details",
    thinking: "Thinking",
    uncertainty: "Uncertainty",
    questionType: "Question type",
    mathAnswer: "Math answer",
    resultAnswer: "Result",
    copyTitle: "Copy",
    copyQuestion: "Question",
    copyAnswer: "Answer",
    clipboardOk: "Copied to clipboard.",
    clipboardFail: "Clipboard unavailable or nothing to copy.",
    copyUsage: "Usage: /copy answer|question|both",
    invalidSetting: "Invalid setting number.",
    invalidValue: "Invalid value.",
    invalidLanguage: "Invalid language. Use tr or en",
    invalidDevice: "Device must be auto, cpu, gpu or cuda.",
    confidenceRange: "Confidence must be between 0 and 1.",
    memoryMin: "Memory size must be at least 1.",
    boolError: "Value must be true or false.",
    settingShowDist: "Show distribution",
    settingMinConf: "Min confidence",
    settingMaxMemory: "Memory size",
    settingLanguage: "Language",
    settingDevice: "Device",
    settingForcePrediction: "Forced AI prediction",
    settingWebResearch: "Web research",
    settingAutoCopy: "Auto-copy answer",
    settingPersistentMemory: "Persistent memory",
    minConf: "Min. confidence",
    maxMem: "Number of recent messages to keep",
    lang: "Language",
    version: "Version",
    disclaimer: "Information may be incorrect; answers are for estimation only.",
    save: "Save",
    saved: "Saved",
    cleared: "Memory cleared",
    conf: "confidence",
    copy: "Copy",
    copied: "Copied",
    wordCount: "Word details",
    lowConf: "Low confidence (below threshold)",
    forced: "AI prediction was forced",
    estimate: "Calculated result",
    calculation: "Calculation / comparison",
    yesNo: "Yes / No answer",
    letterCount: "Letter count",
    countedLetters: "Counted letters",
    requestedPosition: "Requested position",
    valueDetails: "Values",
    vowels: "Vowels",
    consonants: "Consonants",
    letters: "Letters",
    vowel: "Vowels",
    consonant: "Consonants",
    offline: "You are offline — a connection is required for answers."
  }
};

let currentSettings = { show_distribution: true, min_confidence: 0.5, max_memory: 10, language: "tr" };
let installPrompt = null;

// Per-browser session id: the server keeps a private conversation memory
// (and pending math state) per id, so sessions never share memory.
let SESSION_ID = "";
try {
  SESSION_ID = localStorage.getItem("birdil_session_id") || "";
  if (!SESSION_ID) {
    SESSION_ID = (crypto.randomUUID ? crypto.randomUUID()
      : "s" + Date.now().toString(36) + Math.random().toString(36).slice(2));
    localStorage.setItem("birdil_session_id", SESSION_ID);
  }
} catch (e) {
  SESSION_ID = "s" + Date.now().toString(36) + Math.random().toString(36).slice(2);
}

function apiFetch(path, options) {
  options = options || {};
  options.headers = Object.assign({}, options.headers,
    { "X-Session-Id": SESSION_ID });
  return fetch(path, options);
}

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch (e) {
    try {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand("copy");
      document.body.removeChild(ta);
      return ok;
    } catch (e2) {
      return false;
    }
  }
}
let questionHistory = [];
let historyIndex = 0;
let draftQuestion = "";
let lastQuestion = "";
let lastAnswer = "";

const messagesEl = document.getElementById("messages");
const streamEl = document.getElementById("stream");
const chatForm = document.getElementById("chatForm");
const questionInput = document.getElementById("questionInput");
const sendBtn = document.getElementById("sendBtn");
const installBtn = document.getElementById("installBtn");
const themeBtn = document.getElementById("themeBtn");
const settingsPanel = document.getElementById("settingsPanel");
const toggleSettingsBtn = document.getElementById("toggleSettingsBtn");
const forcePredictionEl = document.getElementById("forcePrediction");
const persistentMemoryEl = document.getElementById("persistentMemory");
const webResearchEl = document.getElementById("webResearch");
const autoCopyEl = document.getElementById("autoCopy");
const minConfEl = document.getElementById("minConf");
const minConfValEl = document.getElementById("minConfVal");
const maxMemEl = document.getElementById("maxMem");
const langSelEl = document.getElementById("langSel");
const deviceSelEl = document.getElementById("deviceSel");
const statusMsgEl = document.getElementById("statusMsg");

// Theme persistence
function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("birdil_theme", theme);
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.setAttribute("content", theme === "dark" ? "#09090b" : "#fafafa");
  const icon = document.getElementById("themeIcon");
  if (theme === "dark") {
    icon.innerHTML = '<circle cx="12" cy="12" r="5"/><line x1="12" y1="1" x2="12" y2="3"/><line x1="12" y1="21" x2="12" y2="23"/><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"/><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"/><line x1="1" y1="12" x2="3" y2="12"/><line x1="21" y1="12" x2="23" y2="12"/><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"/><line x1="18.36" y1="5.64" x2="19.78" y2="4.22"/>';
  } else {
    icon.innerHTML = '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>';
  }
}
applyTheme(localStorage.getItem("birdil_theme") || "light");
themeBtn.addEventListener("click", () => {
  const cur = document.documentElement.getAttribute("data-theme") || "light";
  applyTheme(cur === "dark" ? "light" : "dark");
});

// Settings toggle
toggleSettingsBtn.addEventListener("click", () => {
  settingsPanel.classList.toggle("hidden");
});
if (window.innerWidth <= 780) settingsPanel.classList.add("hidden");

function renderEmptyState() {
  const t = I18N[currentSettings.language] || I18N.tr;
  streamEl.innerHTML = "";
  const wrap = document.createElement("div");
  wrap.className = "empty";
  wrap.id = "emptyHint";
  wrap.innerHTML = `<h2>${t.emptyTitle}</h2><p>${t.emptyDesc}</p><div class="capabilities"><div class="capability-title">${t.capabilitiesTitle}</div></div><div class="chips"></div>`;
  const capabilitiesEl = wrap.querySelector(".capabilities");
  t.capabilities.forEach(([title, description, question]) => {
    const card = document.createElement("button");
    card.type = "button";
    card.className = "capability-card";
    card.innerHTML = `<strong>${title}</strong><span>${description}</span>`;
    card.title = question;
    card.addEventListener("click", () => submitQuestion(question));
    capabilitiesEl.appendChild(card);
  });
  const chipsEl = wrap.querySelector(".chips");
  t.chips.forEach((q) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "chip";
    b.textContent = q;
    b.addEventListener("click", () => submitQuestion(q));
    chipsEl.appendChild(b);
  });
  streamEl.appendChild(wrap);
}

function applyLang(lang) {
  const t = I18N[lang] || I18N.tr;
  document.getElementById("resetBtnText").textContent = t.reset;
  document.getElementById("brandSlogan").textContent = t.slogan;
  document.getElementById("installBtnText").textContent = t.install;
  questionInput.placeholder = t.placeholder;
  document.getElementById("settingsTitle").textContent = t.settings;
  document.getElementById("lblForcePrediction").textContent = t.forcePrediction;
  document.getElementById("lblPersistentMemory").textContent = t.persistentMemory;
  document.getElementById("lblWebResearch").textContent = t.webResearch;
  document.getElementById("lblAutoCopy").textContent = t.autoCopy;
  document.getElementById("lblMinConf").textContent = t.minConf;
  document.getElementById("lblMaxMem").textContent = t.maxMem;
  document.getElementById("lblLang").textContent = t.lang;
  document.getElementById("lblDevice").textContent = t.device;
  document.getElementById("lblVersion").textContent = t.version;
  document.getElementById("composerNote").textContent = t.disclaimer;
  document.getElementById("saveBtnText").textContent = t.save;
  statusMsgEl.style.color = "";
  if (document.getElementById("emptyHint")) renderEmptyState();
}

function addUserMessage(text) {
  const empty = document.getElementById("emptyHint");
  if (empty) empty.remove();
  const t = I18N[currentSettings.language] || I18N.tr;
  const row = document.createElement("div");
  row.className = "msg-row user";
  const bubble = document.createElement("div");
  bubble.className = "bubble-user answer-copyable";
  bubble.title = t.copy;
  bubble.addEventListener("click", async () => {
    if (await copyText(text)) {
      bubble.classList.add("copied");
      setTimeout(() => bubble.classList.remove("copied"), 1500);
    }
  });
  bubble.textContent = text;
  row.appendChild(bubble);

  const copyBtn = document.createElement("button");
  copyBtn.type = "button";
  copyBtn.className = "copy-btn";
  copyBtn.title = t.copy;
  copyBtn.setAttribute("aria-label", t.copy);
  copyBtn.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>';
  copyBtn.addEventListener("click", async () => {
    if (await copyText(text)) {
      copyBtn.classList.add("copied");
      copyBtn.title = t.copied;
      setTimeout(() => {
        copyBtn.classList.remove("copied");
        copyBtn.title = t.copy;
      }, 1500);
    }
  });
  // The message bubble itself is the copy target.

  streamEl.appendChild(row);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function renderWebResults(card, data) {
  const t = I18N[currentSettings.language] || I18N.tr;
  if (!Array.isArray(data.web_results) || !data.web_results.length) return;
  const box = document.createElement("details");
  box.className = "web-results";
  box.open = persistentPanelOpen("web", false);
  rememberPanelState("web", box);
  const cap = document.createElement("summary");
  cap.className = "meta";
  cap.textContent = "🔍 " + t.webResults;
  box.appendChild(cap);
  const body = document.createElement("div");
  body.className = "web-results-body";
  box.appendChild(body);
  data.web_results.forEach((item) => {
    const link = document.createElement("a");
    link.className = "wr-title";
    link.href = item.url || "#";
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.textContent = item.title || item.url || "";
    body.appendChild(link);
    if (item.snippet) {
      const snip = document.createElement("div");
      snip.className = "wr-snippet";
      snip.textContent = item.snippet;
      body.appendChild(snip);
    }
    if (item.url) {
      const url = document.createElement("div");
      url.className = "wr-url";
      url.textContent = item.url;
      body.appendChild(url);
    }
  });
  card.appendChild(box);
}

function addBotMessage(data) {
  const t = I18N[currentSettings.language] || I18N.tr;
  const row = document.createElement("div");
  row.className = "msg-row bot";

  const card = document.createElement("div");
  card.className = "answer";

  const head = document.createElement("div");
  head.className = "answer-head";

  const confidence = Number(data.confidence);
  const tokensPerSec = Number(data.tokens_per_sec);
  // A solved math expression is a calculated result, not an unsure class.
  // Do not show the classifier's fallback label ("Bilmiyorum") beside it.
  const labelText = data.answer_is_result ? "" : (data.display_label || data.label || "");
  const mainText = data.answer || labelText;
  const sameLabel = labelText.toLowerCase() === mainText.toLowerCase();

  if (!sameLabel && labelText) {
    const verdict = document.createElement("span");
    verdict.className = `verdict verdict-${data.label_id}`;
    verdict.innerHTML = `<span class="dot"></span>`;
    verdict.appendChild(document.createTextNode(labelText));
    head.appendChild(verdict);
  }

  const meta = document.createElement("span");
  meta.className = "meta";
  meta.textContent = `${(Number.isFinite(confidence) ? confidence : 0).toFixed(2)} ${t.conf} · ${(Number.isFinite(tokensPerSec) ? tokensPerSec : 0).toFixed(0)} tok/s`;
  head.appendChild(meta);

  const copyBtn = document.createElement("button");
  copyBtn.type = "button";
  copyBtn.className = "copy-btn";
  copyBtn.title = t.copy;
  copyBtn.setAttribute("aria-label", t.copy);
  copyBtn.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>';
  copyBtn.addEventListener("click", async () => {
    if (await copyText(mainText)) {
      copyBtn.classList.add("copied");
      copyBtn.title = t.copied;
      setTimeout(() => {
        copyBtn.classList.remove("copied");
        copyBtn.title = t.copy;
      }, 1500);
    }
  });
  card.appendChild(head);

  if (mainText) {
    const main = document.createElement("div");
    main.className = `answer-main verdict-text-${data.label_id} answer-copyable`;
    main.textContent = mainText;
    main.title = t.copy;
    main.setAttribute("role", "button");
    main.setAttribute("tabindex", "0");
    const copyAnswer = async () => {
      if (await copyText(mainText)) {
        main.classList.add("copied");
        setTimeout(() => main.classList.remove("copied"), 1500);
      }
    };
    main.addEventListener("click", copyAnswer);
    main.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        copyAnswer();
      }
    });
    card.appendChild(main);
  }

  const addNote = (text, cls) => {
    const note = document.createElement("div");
    note.className = `answer-note${cls ? " " + cls : ""}`;
    note.textContent = text;
    card.appendChild(note);
  };

  if (data.error) addNote(data.error, "warn");
  if (data.yes_no_answer) addNote(`${t.yesNo}: ${data.yes_no_answer}`);
  if (data.below_threshold) addNote(t.lowConf, "warn");
  if (data.forced_prediction) addNote(t.forced, "warn");
  if (data.conflict_reason) addNote(data.conflict_reason, "warn");

  const detailNodes = [];
  const addDetail = (text, cls) => {
    const el = document.createElement("div");
    el.className = cls || "meta";
    el.textContent = text;
    detailNodes.push(el);
  };

  if (data.math && data.reason && (!data.math_result || data.reason !== data.answer)) {
    addDetail(`${t.calculation}: ${data.reason}`);
  }
  if (data.details && Object.keys(data.details).length) {
    const detailParts = [];
    if (data.details.formula) {
      detailParts.push(data.details.formula);
    }
    if (data.details.letter_count !== undefined) {
      detailParts.push(`${t.letterCount}: ${data.details.letter_count}`);
    }
    if (data.details.counted_letters) {
      detailParts.push(`${t.countedLetters}: ${data.details.counted_letters.join(" ")}`);
    }
    if (data.details.count !== undefined && data.details.kind) {
      detailParts.push(`${t[data.details.kind] || data.details.kind}: ${data.details.count}`);
    }
    if (data.details.requested_index !== undefined) {
      detailParts.push(`${t.requestedPosition}: ${data.details.requested_index}`);
    }
    if (data.details.source_value !== undefined) {
      detailParts.push(`${t.valueDetails}: ${data.details.source_value} ${data.details.source_unit} → ${data.details.converted_value} ${data.details.target_unit}`);
    }
    if (detailParts.length) addDetail(detailParts.join(" · "));
  }
  if (data.text_result && data.details && data.details.word) {
    const parts = [`${t.wordCount}: ${data.details.word}`];
    if (data.details.letter_count !== undefined) {
      parts.push(`${t.letterCount}: ${data.details.letter_count}`);
    }
    if (data.details.counted_letters) {
      parts.push(`${t.countedLetters}: ${data.details.counted_letters.join(" ")}`);
    }
    if (data.details.count !== undefined && data.details.kind) {
      parts.push(`${t[data.details.kind] || data.details.kind}: ${data.details.count}`);
    }
    if (data.details.requested_index !== undefined) {
      parts.push(`${t.requestedPosition}: ${data.details.requested_index}`);
    }
    addDetail(parts.join(" · "));
  }
  if (data.uncertainty_reason) addDetail(`${t.uncertainty}: ${data.uncertainty_reason}`);
  if (data.question_type) addDetail(`${t.questionType}: ${data.question_type}`);

  if (data.probs && data.probs.length) {
    const dist = document.createElement("div");
    dist.className = "dist";
    data.probs.forEach((p) => {
      const barRow = document.createElement("div");
      barRow.className = "bar-row";
      const name = document.createElement("span");
      name.textContent = p.name;
      const pct = document.createElement("span");
      pct.className = "pct";
      pct.textContent = `${(p.prob * 100).toFixed(0)}%`;
      barRow.append(name, pct);
      dist.appendChild(barRow);
    });
    detailNodes.push(dist);
  }

  if (detailNodes.length) {
    const details = document.createElement("details");
    details.className = "answer-details";
    // Show response details by default so the explanation/distribution is
    // immediately visible; users can still collapse it with the summary.
    details.open = persistentPanelOpen("details", true);
    rememberPanelState("details", details);
    const summary = document.createElement("summary");
    summary.textContent = t.details;
    details.appendChild(summary);
    const body = document.createElement("div");
    body.className = "answer-details-body";
    detailNodes.forEach((node) => body.appendChild(node));
    details.appendChild(body);
    card.appendChild(details);
  }

  renderWebResults(card, data);

  row.appendChild(card);
  streamEl.appendChild(row);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return card;
}

async function pollWebResearch(jobId, card, mainEl, displayLabel) {
  const t = I18N[currentSettings.language] || I18N.tr;
  for (let i = 0; i < 30; i++) {
    await new Promise((resolve) => setTimeout(resolve, 500));
    try {
      const res = await apiFetch("/api/web_research?job_id=" + encodeURIComponent(jobId));
      if (!res.ok) return;
      const data = await res.json();
      if (!data.done) continue;
      renderWebResults(card, { web_results: data.results });
      if (data.answer && mainEl && displayLabel) {
        mainEl.textContent = data.answer;
        lastAnswer = data.answer;
        if (currentSettings.auto_copy) copyText(data.answer);
      }
      messagesEl.scrollTop = messagesEl.scrollHeight;
      return;
    } catch (error) {
      console.error("Web research poll failed:", error);
      return;
    }
  }
}

function addInfoMessage(title, lines) {
  const empty = document.getElementById("emptyHint");
  if (empty) empty.remove();
  const t = I18N[currentSettings.language] || I18N.tr;
  const row = document.createElement("div");
  row.className = "msg-row bot";
  const card = document.createElement("div");
  card.className = "answer";
  const head = document.createElement("div");
  head.className = "answer-head";
  const heading = document.createElement("strong");
  heading.textContent = title;
  head.appendChild(heading);
  const copyBtn = document.createElement("button");
  copyBtn.type = "button";
  copyBtn.className = "copy-btn";
  copyBtn.title = t.copy;
  copyBtn.setAttribute("aria-label", t.copy);
  copyBtn.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>';
  copyBtn.addEventListener("click", async () => {
    const text = [title, ...lines].join("\n");
    if (await copyText(text)) {
      copyBtn.classList.add("copied");
      copyBtn.title = t.copied;
      setTimeout(() => {
        copyBtn.classList.remove("copied");
        copyBtn.title = t.copy;
      }, 1500);
    }
  });
  head.appendChild(copyBtn);
  card.appendChild(head);
  for (const line of lines) {
    const p = document.createElement("p");
    p.textContent = line;
    card.appendChild(p);
  }
  row.appendChild(card);
  streamEl.appendChild(row);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function parseBoolSetting(value) {
  const v = String(value).toLowerCase();
  if (["true", "1", "yes", "evet", "on"].includes(v)) return true;
  if (["false", "0", "no", "hayır", "off"].includes(v)) return false;
  return null;
}

function persistentPanelOpen(key, fallback) {
  try {
    const value = localStorage.getItem(`birdil_panel_${key}`);
    return value === null ? fallback : value === "1";
  } catch (_) { return fallback; }
}

function rememberPanelState(key, element) {
  element.addEventListener("toggle", () => {
    try { localStorage.setItem(`birdil_panel_${key}`, element.open ? "1" : "0"); }
    catch (_) {}
  });
}

function syncSettingsUI(data) {
  currentSettings = data;
  forcePredictionEl.checked = !!data.force_prediction;
  persistentMemoryEl.checked = !!data.persistent_memory;
  webResearchEl.checked = !!data.web_research;
  autoCopyEl.checked = !!data.auto_copy;
  minConfEl.value = data.min_confidence;
  minConfValEl.textContent = Number(data.min_confidence).toFixed(2);
  maxMemEl.value = data.max_memory;
  langSelEl.value = data.language;
  deviceSelEl.value = data.device === "gpu" ? "cuda" : (data.device || "auto");
  applyLang(data.language);
}

async function applySettingCommand(idxText, rawValue, t) {
  const idx = parseInt(idxText, 10);
  const value = String(rawValue);
  const payload = {};
  let label = "";
  if (!Number.isInteger(idx) || idx < 1 || idx > 8) {
    addInfoMessage(t.settings, [t.invalidSetting]);
    return;
  }
  if (idx === 1) {
    const val = Number(value);
    if (!Number.isFinite(val) || val < 0 || val > 1) {
      addInfoMessage(t.settings, [t.confidenceRange]); return;
    }
    payload.min_confidence = val; label = t.settingMinConf;
  } else if (idx === 2) {
    const val = parseInt(value, 10);
    if (!Number.isInteger(val) || val < 1) {
      addInfoMessage(t.settings, [t.memoryMin]); return;
    }
    payload.max_memory = val; label = t.settingMaxMemory;
  } else if (idx === 3) {
    const v = value.toLowerCase();
    if (!["tr", "en", "turkish", "english", "türkçe", "ingilizce"].includes(v)) {
      addInfoMessage(t.settings, [t.invalidLanguage]); return;
    }
    payload.language = (v === "tr" || v === "turkish" || v === "türkçe") ? "tr" : "en";
    label = t.settingLanguage;
  } else if (idx === 4) {
    const v = value.toLowerCase();
    if (!["auto", "cpu", "cuda", "gpu"].includes(v)) {
      addInfoMessage(t.settings, [t.invalidDevice]); return;
    }
    payload.device = v; label = t.settingDevice;
  } else {
    const val = parseBoolSetting(value);
    if (val === null) { addInfoMessage(t.settings, [t.boolError]); return; }
    if (idx === 5) { payload.force_prediction = val; label = t.settingForcePrediction; }
    else if (idx === 6) { payload.web_research = val; label = t.settingWebResearch; }
    else if (idx === 7) { payload.auto_copy = val; label = t.settingAutoCopy; }
    else { payload.persistent_memory = val; label = t.settingPersistentMemory; }
  }
  const response = await apiFetch("/api/settings", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
  syncSettingsUI(data);
  const shown = "language" in payload ? data.language
    : "device" in payload ? data.device
    : "min_confidence" in payload ? data.min_confidence
    : "max_memory" in payload ? data.max_memory
    : Object.values(payload)[0];
  addInfoMessage(t.settings, [`${label}: ${shown}`]);
}

async function handleCommand(text) {
  const parts = text.trim().split(/\s+/);
  const command = parts[0].toLowerCase();
  const t = I18N[currentSettings.language] || I18N.tr;
  if (command === "/help") {
    addInfoMessage(t.helpTitle, [t.commandHelp]);
  } else if (command === "/status") {
    const response = await apiFetch("/api/settings");
    const settings = await response.json();
    if (!response.ok) throw new Error(settings.error || `HTTP ${response.status}`);
    addInfoMessage(t.statusTitle, [
      `${t.statusDevice}: ${settings.device}`,
      `${t.statusVersion}: ${settings.model_version || "-"}`,
      `${t.statusModel}: ${settings.model || "small_lm"}`,
      `${t.statusMemory}: ${settings.memory_size}/${settings.max_memory}`,
      `${t.statusTokenizer}: ${settings.tokenizer_length || "—"}`
    ]);
  } else if (command === "/memory") {
    const response = await apiFetch("/api/memory");
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
    if (!data.memory.length) {
      addInfoMessage(t.memoryTitle, [t.memoryEmpty]);
    } else {
      addInfoMessage(t.memoryTitle, data.memory.map((entry, index) =>
        `${index + 1}. ${entry.question} → ${entry.answer || entry.label} (${Number(entry.confidence).toFixed(2)})`
      ));
    }
  } else if (command === "/reset") {
    const response = await apiFetch("/api/reset", { method: "POST" });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
    renderEmptyState();
  } else if (command === "/copy") {
    const which = (parts[1] || "answer").toLowerCase();
    let payload = "";
    if (which === "answer" || which === "cevap") {
      payload = lastAnswer;
    } else if (which === "question" || which === "soru") {
      payload = lastQuestion;
    } else if (which === "both" || which === "ikisi") {
      if (lastQuestion || lastAnswer) {
        payload = `${t.copyQuestion}: ${lastQuestion}\n${t.copyAnswer}: ${lastAnswer}`;
      }
    } else {
      addInfoMessage(t.copyTitle, [t.copyUsage]);
      return;
    }
    if (!payload) {
      addInfoMessage(t.copyTitle, [t.clipboardFail]);
    } else if (await copyText(payload)) {
      addInfoMessage(t.copyTitle, [t.clipboardOk]);
    } else {
      addInfoMessage(t.copyTitle, [t.clipboardFail]);
    }
  } else if (command === "/settings" || command === "/set") {
    if (parts.length >= 3) {
      await applySettingCommand(parts[1], parts.slice(2).join(" "), t);
    } else {
      settingsPanel.classList.remove("hidden");
    }
  } else {
    addInfoMessage(t.helpTitle, [t.commandError]);
  }
}

let isBusy = false;
let loadingRow = null;

function showLoading() {
  if (loadingRow) return;
  const t = I18N[currentSettings.language] || I18N.tr;
  const row = document.createElement("div");
  row.className = "msg-row bot";
  row.id = "loadingRow";
  row.className = "msg-row bot loading-row";
  const indicator = document.createElement("div");
  indicator.className = "loading-indicator";
  indicator.setAttribute("role", "status");
  indicator.setAttribute("aria-live", "polite");
  const spinner = document.createElement("span");
  spinner.className = "spinner";
  spinner.setAttribute("aria-hidden", "true");
  const label = document.createElement("span");
  label.textContent = t.thinking;
  const dots = document.createElement("span");
  dots.className = "dots";
  dots.setAttribute("aria-hidden", "true");
  dots.innerHTML = "<span>.</span><span>.</span><span>.</span>";
  indicator.append(spinner, label, dots);
  row.appendChild(indicator);
  streamEl.appendChild(row);
  loadingRow = row;
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function hideLoading() {
  if (!loadingRow) return;
  const row = loadingRow;
  loadingRow = null;
  row.classList.add("fade-out");
  setTimeout(() => row.remove(), 180);
}

async function submitQuestion(text) {
  const clean = text.trim();
  if (!clean || isBusy) return;
  if (clean.startsWith("/")) {
    isBusy = true;
    questionInput.value = "";
    try {
      await handleCommand(clean);
    } catch (error) {
      console.error("Command failed:", error);
      addInfoMessage("Error", [error.message]);
    } finally {
      isBusy = false;
      questionInput.focus();
    }
    return;
  }
  if (!questionHistory.length || questionHistory[questionHistory.length - 1] !== clean) {
    questionHistory.push(clean);
  }
  historyIndex = questionHistory.length;
  draftQuestion = "";
  questionInput.value = "";
  isBusy = true;
  sendBtn.disabled = true;
  addUserMessage(clean);
  showLoading();
  try {
    const res = await apiFetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: clean })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    const answerText = data.answer || data.display_label || data.label || "";
    lastQuestion = clean;
    lastAnswer = answerText;
    if (currentSettings.auto_copy && answerText) {
      copyText(answerText);
    }
    hideLoading();
    const card = addBotMessage(data);
    if (data.web_job_id) {
      const mainEl = card.querySelector(".answer-main");
      pollWebResearch(data.web_job_id, card, mainEl, data.display_label || data.label);
    }
  } catch (error) {
    console.error("Failed to get an answer:", error);
    hideLoading();
    addBotMessage({
      label_id: 1,
      label: currentSettings.language === "en" ? "Request failed" : "İstek başarısız",
      confidence: 0,
      tokens_per_sec: 0,
      error: error.message
    });
  } finally {
    hideLoading();
    isBusy = false;
    sendBtn.disabled = false;
    questionInput.focus();
  }
}

async function loadSettings() {
  const res = await apiFetch("/api/settings");
  const data = await res.json();
  syncSettingsUI(data);
  const versionValEl = document.getElementById("versionVal");
  if (versionValEl) versionValEl.textContent = data.model_version || "—";
  renderEmptyState();
}

let settingsSaveTimer = null;
let settingsSavePending = false;
let settingsSavePromise = Promise.resolve();

async function saveSettings() {
  const saveButton = document.getElementById("saveSettingsBtn");
  if (settingsSavePending) {
    await settingsSavePromise;
    return saveSettings();
  }
  const payload = {
    show_distribution: true,
    force_prediction: forcePredictionEl.checked,
    persistent_memory: persistentMemoryEl.checked,
    web_research: webResearchEl.checked,
    auto_copy: autoCopyEl.checked,
    min_confidence: parseFloat(minConfEl.value),
    max_memory: parseInt(maxMemEl.value, 10) || 10,
    language: langSelEl.value,
    device: deviceSelEl.value
  };
  settingsSavePending = true;
  saveButton.disabled = true;
  settingsSavePromise = (async () => {
  try {
    const res = await apiFetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    syncSettingsUI(data);
  } catch (error) {
    console.error("Failed to save settings:", error);
    statusMsgEl.textContent = error.message;
    statusMsgEl.style.color = "var(--no)";
    throw error;
  } finally {
    settingsSavePending = false;
    saveButton.disabled = false;
  }
  })();
  return settingsSavePromise;
}

function scheduleSettingsSave() {
  clearTimeout(settingsSaveTimer);
  settingsSaveTimer = setTimeout(saveSettings, 250);
}

minConfEl.addEventListener("input", () => {
  minConfValEl.textContent = Number(minConfEl.value).toFixed(2);
  scheduleSettingsSave();
});
forcePredictionEl.addEventListener("change", scheduleSettingsSave);
persistentMemoryEl.addEventListener("change", scheduleSettingsSave);
webResearchEl.addEventListener("change", scheduleSettingsSave);
autoCopyEl.addEventListener("change", scheduleSettingsSave);
minConfEl.addEventListener("change", scheduleSettingsSave);
maxMemEl.addEventListener("change", scheduleSettingsSave);
langSelEl.addEventListener("change", () => {
  applyLang(langSelEl.value);
  scheduleSettingsSave();
});
deviceSelEl.addEventListener("change", scheduleSettingsSave);

document.getElementById("saveSettingsBtn").addEventListener("click", async () => {
  const hadScheduledSave = settingsSaveTimer !== null;
  clearTimeout(settingsSaveTimer);
  try {
    if (settingsSavePending) await settingsSavePromise;
    else if (hadScheduledSave) await saveSettings();
  } catch {
    return;
  }
  settingsPanel.classList.add("hidden");
});

document.getElementById("resetBtn").addEventListener("click", async () => {
  await apiFetch("/api/reset", { method: "POST" });
  renderEmptyState();
  statusMsgEl.textContent = (I18N[currentSettings.language] || I18N.tr).cleared;
  setTimeout(() => { statusMsgEl.textContent = ""; }, 1800);
});

chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  submitQuestion(questionInput.value);
});

questionInput.addEventListener("keydown", (event) => {
  if (event.key !== "ArrowUp" && event.key !== "ArrowDown") return;
  const atStart = questionInput.selectionStart === 0 && questionInput.selectionEnd === 0;
  const atEnd = questionInput.selectionStart === questionInput.value.length &&
    questionInput.selectionEnd === questionInput.value.length;
  if ((event.key === "ArrowUp" && questionInput.value && !atStart) ||
      (event.key === "ArrowDown" && questionInput.value && !atEnd)) return;
  if (event.key === "ArrowUp" && historyIndex > 0) {
    if (historyIndex === questionHistory.length) draftQuestion = questionInput.value;
    historyIndex -= 1;
    questionInput.value = questionHistory[historyIndex];
    event.preventDefault();
  } else if (event.key === "ArrowDown" && historyIndex < questionHistory.length) {
    historyIndex += 1;
    questionInput.value = historyIndex === questionHistory.length
      ? draftQuestion
      : questionHistory[historyIndex];
    event.preventDefault();
  }
});

window.addEventListener("beforeinstallprompt", (event) => {
  event.preventDefault();
  installPrompt = event;
  installBtn.hidden = false;
});
installBtn.addEventListener("click", async () => {
  if (!installPrompt) return;
  installPrompt.prompt();
  await installPrompt.userChoice;
  installPrompt = null;
  installBtn.hidden = true;
});
if ("serviceWorker" in navigator) {
  window.addEventListener("load", () => navigator.serviceWorker.register("/sw.js"));
}
window.addEventListener("offline", () => {
  statusMsgEl.textContent = (I18N[currentSettings.language] || I18N.tr).offline;
});
window.addEventListener("online", () => {
  statusMsgEl.textContent = "";
});

loadSettings();
</script>
</body>
</html>
"""


def _memory_owner(session_id: str) -> str:
    return session_id or "anonymous"


def predict(text: str, session_id: str = "") -> dict:
    if PREDICTOR is None:
        raise RuntimeError("Model yüklenemedi / Model is not loaded")
    with STATE_LOCK:
        if session_id:
            settings = _get_session_settings(session_id)
            ctx = _get_context(session_id, create=True)
        else:
            # No session ID: use global defaults and a fresh temporary context
            # so that direct API callers do not share memory across users.
            settings = SETTINGS
            ctx = ConversationContext(max_memory=SETTINGS["max_memory"])
        result = PREDICTOR.predict(text, dict(settings), context=ctx)
        if settings.get("persistent_memory") and ctx is not None:
            save_entries(MEMORY_FILE, _memory_owner(session_id),
                         ctx.snapshot())
        if should_show_web_results(result, settings):
            result["web_searched"] = True
            # Serve cached results immediately; otherwise hand the network
            # request to the dedicated research worker so /api/chat stays fast.
            cached = cached_web_research(text)
            if cached is not None:
                result["web_results"] = cached
                answer = pick_web_answer(cached, text)
                if answer and result.get("label_id") == 2:
                    result["web_answer"] = answer
                    result["answer"] = answer
            else:
                result["web_job_id"] = _enqueue_research(text, session_id)
        return result


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def _send_json(self, payload: dict, status: int = 200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, body: bytes, content_type: str, status: int = 200,
                    cache_control: str = "no-cache"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache_control)
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or "0")
        if length > MAX_BODY_BYTES:
            raise PayloadTooLarge()
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        return data if isinstance(data, dict) else {}

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/":
            self._send_bytes(HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8",
                             cache_control="no-cache")
        elif path == "/manifest.webmanifest":
            self._send_bytes(MANIFEST.encode("utf-8"), "application/manifest+json; charset=utf-8",
                             cache_control="public, max-age=3600")
        elif path == "/sw.js":
            self._send_bytes(SERVICE_WORKER.encode("utf-8"), "application/javascript; charset=utf-8",
                             cache_control="no-cache")
        elif path == "/icon.svg":
            self._send_bytes(ICON_SVG.encode("utf-8"), "image/svg+xml",
                             cache_control="public, max-age=86400")
        elif path == "/offline":
            self._send_bytes(OFFLINE_HTML.encode("utf-8"), "text/html; charset=utf-8",
                             cache_control="no-cache")
        elif path == "/api/health":
            self._send_json({
                "ok": PREDICTOR is not None,
                "pid": os.getpid(),
                "port": BOUND_PORT,
                "device": str(DEVICE),
                "model": "small_lm" if MODEL is not None else None,
            })
        elif path == "/api/settings":
            with STATE_LOCK:
                session = _session_id(self)
                payload = dict(SETTINGS)
                if session and session in SESSION_SETTINGS:
                    payload.update(SESSION_SETTINGS[session])
                payload["memory_size"] = _memory_size(session)
                payload["model"] = "small_lm" if MODEL is not None else None
                payload["model_version"] = (read_version(str(MODEL_DIR)).get("version", "")
                                            if MODEL is not None else "")
                payload["tokenizer_length"] = TOKENIZER.max_len if TOKENIZER else None
                self._send_json(payload)
        elif path == "/api/web_research":
            job_id = urllib.parse.parse_qs(
                urllib.parse.urlparse(self.path).query).get("job_id", [""])[0]
            job = _research_job_status(job_id, _session_id(self))
            if job is None:
                self._send_json({"error": "Unknown research job"}, status=404)
                return
            payload = {"done": job["done"], "results": job["results"]}
            if job["done"]:
                payload["answer"] = job["answer"]
            self._send_json(payload)
        elif path == "/api/memory":
            with STATE_LOCK:
                ctx = _get_context(_session_id(self), create=False)
                label_ids = {"evet/yes": 0, "hayır/no": 1,
                             "bilmiyorum/unsure": 2}
                memory = []
                for entry in (list(ctx.memory) if ctx is not None else []):
                    item = dict(entry)
                    item["answer"] = get_varied_response(
                        label_ids.get(item.get("label"), 2),
                        item.get("question", ""))
                    memory.append(item)
                self._send_json({"memory": memory})
        else:
            self._send_json({"error": "Not found"}, status=404)

    def do_POST(self):
        global SETTINGS, MODEL, TOKENIZER, LABEL_NAMES, DEVICE, PREDICTOR
        try:
            data = self._read_json()
        except PayloadTooLarge:
            self._send_json({"error": "Request too large"}, status=413)
            return
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
            self._send_json({"error": "Invalid JSON"}, status=400)
            return

        if self.path == "/api/chat":
            if _rate_limited(self.client_address[0]):
                self._send_json({"error": "Rate limit exceeded"}, status=429)
                return
            msg = str(data.get("message", "")).strip()
            if not msg:
                self._send_json({"error": "Empty message"}, status=400)
                return
            if len(msg) > MAX_MESSAGE_CHARS:
                self._send_json({"error": "Message too long"}, status=400)
                return
            session_id = (_session_id(self)
                          or _valid_session_id(data.get("session_id")))
            try:
                self._send_json(predict(msg, session_id))
            except RuntimeError as exc:
                self._send_json({"error": str(exc)}, status=503)
            except Exception:
                self._send_json({"error": "Prediction failed"}, status=500)
        elif self.path == "/api/settings":
            try:
                with STATE_LOCK:
                    session = _session_id(self)
                    # Per-session overrides: start from global defaults, apply
                    # only the fields the client sent.  Missing keys stay at
                    # the global default so one user's change never leaks to others.
                    updated = dict(SETTINGS)
                    for key in ("force_prediction", "persistent_memory",
                                "web_research", "auto_copy"):
                        if key in data:
                            updated[key] = _setting_bool(data[key])
                    if "min_confidence" in data:
                        updated["min_confidence"] = max(
                            0.0, min(1.0, float(data["min_confidence"])))
                    if "max_memory" in data:
                        updated["max_memory"] = max(
                            1, min(100, int(data["max_memory"])))
                    if data.get("language") in ("tr", "en"):
                        updated["language"] = data["language"]
                    if data.get("device") in ("auto", "cpu", "cuda", "gpu"):
                        requested = "cuda" if data["device"] == "gpu" else data["device"]
                        new_device = resolve_device(requested)  # fail clearly when CUDA is unavailable
                        if str(new_device) != str(DEVICE):
                            new_model, new_tokenizer, new_labels = load_model(
                                str(MODEL_DIR), device=str(new_device)
                            )
                            MODEL, TOKENIZER, LABEL_NAMES = (
                                new_model, new_tokenizer, new_labels)
                            DEVICE = str(new_device)
                            if PREDICTOR is None:
                                PREDICTOR = Predictor(
                                    MODEL, TOKENIZER, DEVICE, LABEL_NAMES)
                            else:
                                PREDICTOR.bind(
                                    MODEL, TOKENIZER, DEVICE, LABEL_NAMES)
                        updated["device"] = requested
                    # Store only the fields that differ from global defaults as per-session overrides
                    overrides = {
                        k: v for k, v in updated.items()
                        if v != SETTINGS.get(k)}
                    if session:
                        # Remove cleared overrides; otherwise switching a
                        # setting back to the global value would leave the old
                        # per-session value shadowing it on the next request.
                        session_overrides = dict(SESSION_SETTINGS.get(session, {}))
                        for key in list(session_overrides):
                            if key not in overrides:
                                session_overrides.pop(key, None)
                        session_overrides.update(overrides)
                        if session_overrides:
                            SESSION_SETTINGS[session] = session_overrides
                        else:
                            SESSION_SETTINGS.pop(session, None)
                        # Resize only this session's context
                        ctx = _get_context(session, create=True)
                        if ctx is not None:
                            ctx.resize(overrides.get(
                                "max_memory", SETTINGS["max_memory"]))
                    # Respond with global defaults merged with per-session overrides
                    response = dict(SETTINGS)
                    if session and session in SESSION_SETTINGS:
                        response.update(SESSION_SETTINGS[session])
                    response["memory_size"] = _memory_size(session)
                    response["model_version"] = (
                        read_version(str(MODEL_DIR)).get("version", "")
                        if MODEL is not None else "")
                self._send_json(response)
            except (TypeError, ValueError, OSError, RuntimeError) as exc:
                self._send_json({"error": f"Invalid settings: {exc}"}, status=400)
        elif self.path == "/api/reset":
            with STATE_LOCK:
                session_id = _session_id(self)
                ctx = _get_context(session_id, create=False)
                if ctx is not None:
                    ctx.clear()
                # Clear persistent storage for this session even when the
                # in-memory context is absent (e.g. after a server restart),
                # so a reset truly starts the session from a clean slate.
                if _get_session_settings(session_id).get("persistent_memory"):
                    save_entries(MEMORY_FILE, _memory_owner(session_id), [])
                self._send_json({"ok": True})
        else:
            self._send_json({"error": "Not found"}, status=404)


def main():
    global BOUND_PORT
    # Single-threaded server on purpose: torch inference on this build
    # segfaults in non-main threads, and the model is a single shared
    # instance anyway, so requests are serialized here.
    server = None
    bound_port = PORT
    for candidate in range(PORT, PORT + 20):
        try:
            server = HTTPServer((HOST, candidate), Handler)
            bound_port = candidate
            if candidate != PORT and STRICT_PORT:
                server.server_close()
                raise RuntimeError(
                    f"Port {PORT} is in use and strict port mode is enabled")
            break
        except OSError as exc:
            if candidate == PORT + 19:
                raise RuntimeError(
                    f"Could not bind to any port in {PORT}-{candidate}: {exc}") from exc
            continue
    BOUND_PORT = bound_port

    print(f"birdil - Web UI running at http://{HOST}:{bound_port} (device: {DEVICE})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nGörüşmek üzere! Bye!")
        server.server_close()


if __name__ == "__main__":
    main()
