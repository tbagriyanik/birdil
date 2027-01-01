"""Simple zero-dependency Web UI for birdil (chat + settings).

Run:
    py run_web.py
Then open the printed URL in your browser.
"""

from collections import deque
import json
import os
import sys
import time
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

from model.small_lm import build_attention_mask, load_model, resolve_device
from model.math_solver import solve_math_text

MODEL_DIR = ROOT_DIR / "runs" / "small_lm"
SETTINGS_FILE = MODEL_DIR / "settings.json"
HOST = "127.0.0.1"
PORT = int(os.environ.get("PORT", "8080"))

DEFAULT_SETTINGS = {
    "show_distribution": True,
    "min_confidence": 0.3,
    "max_memory": 10,
    "language": "tr",
    "device": "auto",
}


def load_settings() -> dict:
    settings = dict(DEFAULT_SETTINGS)
    if SETTINGS_FILE.exists():
        try:
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if isinstance(saved, dict):
                settings.update(saved)
        except (OSError, json.JSONDecodeError):
            pass
    settings["show_distribution"] = bool(settings.get("show_distribution", True))
    try:
        settings["min_confidence"] = max(0.0, min(1.0, float(settings.get("min_confidence", 0.3))))
    except (TypeError, ValueError):
        settings["min_confidence"] = 0.3
    try:
        settings["max_memory"] = max(1, min(100, int(settings.get("max_memory", 10))))
    except (TypeError, ValueError):
        settings["max_memory"] = 10
    if settings.get("language") not in ("tr", "en"):
        settings["language"] = "tr"
    if settings.get("device") not in ("auto", "cpu", "cuda", "gpu"):
        settings["device"] = "auto"
    if settings["device"] == "gpu":
        settings["device"] = "cuda"
    return settings


def save_settings(settings: dict) -> None:
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2, ensure_ascii=False)


SETTINGS = load_settings()
try:
    DEVICE = resolve_device(SETTINGS["device"])
except (ValueError, RuntimeError):
    DEVICE = resolve_device("auto")
MODEL, TOKENIZER, LABEL_NAMES = load_model(str(MODEL_DIR), device=str(DEVICE))
MEMORY = deque(maxlen=SETTINGS["max_memory"])
STATE_LOCK = threading.RLock()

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
  "name": "Birdil — Soru Asistanı",
  "short_name": "Birdil",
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
SERVICE_WORKER = """const CACHE = "birdil-shell-v2";
const ASSETS = ["/", "/manifest.webmanifest", "/icon.svg"];
self.addEventListener("install", event => {
  event.waitUntil(caches.open(CACHE).then(cache => cache.addAll(ASSETS)).then(() => self.skipWaiting()));
});
self.addEventListener("activate", event => event.waitUntil(self.clients.claim()));
self.addEventListener("fetch", event => {
  if (event.request.method !== "GET") return;
  event.respondWith(fetch(event.request).catch(() => {
    if (event.request.mode === "navigate") return caches.match("/");
    return caches.match(event.request);
  }));
});
"""

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<meta name="theme-color" content="#fafafa" />
<meta name="description" content="Birdil soru sınıflandırma asistanı" />
<link rel="manifest" href="/manifest.webmanifest" />
<link rel="icon" href="/icon.svg" type="image/svg+xml" />
<link rel="apple-touch-icon" href="/icon.svg" />
<title>birdil</title>
<style>
  :root {
    --bg: #fafafa;
    --surface: #ffffff;
    --surface-2: #f4f4f5;
    --border: #e4e4e7;
    --border-strong: #d4d4d8;
    --text: #18181b;
    --text-2: #52525b;
    --muted: #71717a;
    --user-bg: #18181b;
    --user-text: #fafafa;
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
    --bg: #09090b;
    --surface: #111114;
    --surface-2: #18181b;
    --border: #27272a;
    --border-strong: #3f3f46;
    --text: #f4f4f5;
    --text-2: #a1a1aa;
    --muted: #71717a;
    --user-bg: #f4f4f5;
    --user-text: #09090b;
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
  }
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
  .msg-row.user { justify-content: flex-end; }
  .msg-row.bot { justify-content: flex-start; }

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
    max-width: 460px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .answer-head {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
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
  .warn {
    font-size: 12px;
    color: var(--unsure);
  }

  .dist {
    display: flex;
    flex-direction: column;
    gap: 5px;
    padding: 8px 12px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
  }
  .bar-row {
    display: grid;
    grid-template-columns: 118px 1fr 38px;
    align-items: center;
    gap: 10px;
    font-size: 11.5px;
    color: var(--text-2);
    font-variant-numeric: tabular-nums;
  }
  .bar-row .pct {
    text-align: right;
    color: var(--muted);
  }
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
    background: linear-gradient(to top, var(--bg) 70%, transparent);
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
  }
  aside.hidden { display: none; }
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
  }
</style>
</head>
<body>
  <header>
    <div class="brand">
      <span class="brand-name">birdil</span>
      <span class="brand-sep">/</span>
      <span class="brand-meta" id="brandSlogan">Küçük ama net bir soru modeli</span>
    </div>
    <div class="header-actions">
      <button class="btn" id="installBtn" type="button" hidden>Yükle</button>
      <button class="btn btn-ghost btn-icon" id="themeBtn" type="button" title="Tema" aria-label="Tema">
        <svg id="themeIcon" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>
      </button>
      <button class="btn btn-ghost" id="resetBtn" type="button">Temizle</button>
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
      </div>
    </section>

    <aside id="settingsPanel" class="hidden">
      <div class="aside-head">
        <h2 id="settingsTitle">Ayarlar</h2>
      </div>
      <div class="aside-body">
        <div class="field">
          <div class="field-row">
            <label for="showDist" id="lblShowDist">Olasılık dağılımı</label>
            <label class="switch">
              <input id="showDist" type="checkbox" />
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
          <label for="maxMem" id="lblMaxMem">Hafıza boyutu</label>
          <input id="maxMem" type="number" min="1" max="100" />
        </div>
        <div class="field">
          <label for="langSel" id="lblLang">Dil</label>
          <select id="langSel">
            <option value="tr">Türkçe</option>
            <option value="en">English</option>
          </select>
        </div>
      </div>
      <div class="aside-foot">
        <button class="btn btn-primary" id="saveSettingsBtn" type="button">Kaydet</button>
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
    emptyDesc: "Evet, hayır veya bilmiyorum olarak sınıflandırmak için bir soru yazın.",
    chips: ["Hava güzel mi?", "Telefonun yok mu?", "2+2 = 4 midir?", "What time is it?"],
    settings: "Ayarlar",
    showDist: "Olasılık dağılımı",
    minConf: "Min. güven eşiği",
    maxMem: "Hafıza boyutu",
    lang: "Dil",
    save: "Kaydet",
    saved: "Kaydedildi",
    cleared: "Hafıza temizlendi",
    conf: "güven",
    lowConf: "Düşük güven (eşik altı)"
  },
  en: {
    install: "Install",
    slogan: "A small, sharp question model",
    reset: "Clear",
    placeholder: "Ask a Turkish or English question...",
    emptyTitle: "What would you like to ask?",
    emptyDesc: "Enter a question to classify it as yes, no, or unsure.",
    chips: ["Is the weather nice?", "Do you not have a phone?", "Is 2+2 equal to 4?", "Saat kaç?"],
    settings: "Settings",
    showDist: "Show distribution",
    minConf: "Min. confidence",
    maxMem: "Memory size",
    lang: "Language",
    save: "Save",
    saved: "Saved",
    cleared: "Memory cleared",
    conf: "confidence",
    lowConf: "Low confidence (below threshold)"
  }
};

let currentSettings = { show_distribution: true, min_confidence: 0.3, max_memory: 10, language: "tr" };
let installPrompt = null;

const messagesEl = document.getElementById("messages");
const streamEl = document.getElementById("stream");
const chatForm = document.getElementById("chatForm");
const questionInput = document.getElementById("questionInput");
const sendBtn = document.getElementById("sendBtn");
const installBtn = document.getElementById("installBtn");
const themeBtn = document.getElementById("themeBtn");
const settingsPanel = document.getElementById("settingsPanel");
const toggleSettingsBtn = document.getElementById("toggleSettingsBtn");
const showDistEl = document.getElementById("showDist");
const minConfEl = document.getElementById("minConf");
const minConfValEl = document.getElementById("minConfVal");
const maxMemEl = document.getElementById("maxMem");
const langSelEl = document.getElementById("langSel");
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
  wrap.innerHTML = `<h2>${t.emptyTitle}</h2><p>${t.emptyDesc}</p><div class="chips"></div>`;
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
  document.getElementById("resetBtn").textContent = t.reset;
  document.getElementById("brandSlogan").textContent = t.slogan;
  installBtn.textContent = t.install;
  questionInput.placeholder = t.placeholder;
  document.getElementById("settingsTitle").textContent = t.settings;
  document.getElementById("lblShowDist").textContent = t.showDist;
  document.getElementById("lblMinConf").textContent = t.minConf;
  document.getElementById("lblMaxMem").textContent = t.maxMem;
  document.getElementById("lblLang").textContent = t.lang;
  document.getElementById("saveSettingsBtn").textContent = t.save;
  if (document.getElementById("emptyHint")) renderEmptyState();
}

function addUserMessage(text) {
  const empty = document.getElementById("emptyHint");
  if (empty) empty.remove();
  const row = document.createElement("div");
  row.className = "msg-row user";
  const bubble = document.createElement("div");
  bubble.className = "bubble-user";
  bubble.textContent = text;
  row.appendChild(bubble);
  streamEl.appendChild(row);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function addBotMessage(data) {
  const t = I18N[currentSettings.language] || I18N.tr;
  const row = document.createElement("div");
  row.className = "msg-row bot";

  const card = document.createElement("div");
  card.className = "answer";

  const head = document.createElement("div");
  head.className = "answer-head";

  const verdict = document.createElement("span");
  verdict.className = `verdict verdict-${data.label_id}`;
  verdict.innerHTML = `<span class="dot"></span>`;
  verdict.appendChild(document.createTextNode(data.label));
  head.appendChild(verdict);

  const meta = document.createElement("span");
  meta.className = "meta";
  meta.textContent = `${data.confidence.toFixed(2)} ${t.conf} · ${data.tokens_per_sec.toFixed(0)} tok/s`;
  head.appendChild(meta);
  card.appendChild(head);

  if (data.below_threshold) {
    const warn = document.createElement("div");
    warn.className = "warn";
    warn.textContent = t.lowConf;
    card.appendChild(warn);
  }

  if (currentSettings.show_distribution && data.probs) {
    const dist = document.createElement("div");
    dist.className = "dist";
    data.probs.forEach((p, idx) => {
      const barRow = document.createElement("div");
      barRow.className = "bar-row";
      barRow.innerHTML = `
        <span>${p.name}</span>
        <div class="bar-track"><div class="bar-fill bar-${idx}" style="width:${(p.prob * 100).toFixed(1)}%"></div></div>
        <span class="pct">${(p.prob * 100).toFixed(0)}%</span>
      `;
      dist.appendChild(barRow);
    });
    card.appendChild(dist);
  }

  row.appendChild(card);
  streamEl.appendChild(row);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

async function submitQuestion(text) {
  const clean = text.trim();
  if (!clean) return;
  questionInput.value = "";
  sendBtn.disabled = true;
  addUserMessage(clean);
  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: clean })
    });
    const data = await res.json();
    addBotMessage(data);
  } finally {
    sendBtn.disabled = false;
    questionInput.focus();
  }
}

async function loadSettings() {
  const res = await fetch("/api/settings");
  const data = await res.json();
  currentSettings = data;
  showDistEl.checked = !!data.show_distribution;
  minConfEl.value = data.min_confidence;
  minConfValEl.textContent = Number(data.min_confidence).toFixed(2);
  maxMemEl.value = data.max_memory;
  langSelEl.value = data.language;
  applyLang(data.language);
  renderEmptyState();
}

minConfEl.addEventListener("input", () => {
  minConfValEl.textContent = Number(minConfEl.value).toFixed(2);
});
langSelEl.addEventListener("change", () => applyLang(langSelEl.value));

document.getElementById("saveSettingsBtn").addEventListener("click", async () => {
  const payload = {
    show_distribution: showDistEl.checked,
    min_confidence: parseFloat(minConfEl.value),
    max_memory: parseInt(maxMemEl.value, 10) || 10,
    language: langSelEl.value
  };
  const res = await fetch("/api/settings", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });
  currentSettings = await res.json();
  applyLang(currentSettings.language);
  statusMsgEl.textContent = (I18N[currentSettings.language] || I18N.tr).saved;
  setTimeout(() => { statusMsgEl.textContent = ""; }, 1800);
});

document.getElementById("resetBtn").addEventListener("click", async () => {
  await fetch("/api/reset", { method: "POST" });
  renderEmptyState();
  statusMsgEl.textContent = (I18N[currentSettings.language] || I18N.tr).cleared;
  setTimeout(() => { statusMsgEl.textContent = ""; }, 1800);
});

chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  submitQuestion(questionInput.value);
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

loadSettings();
</script>
</body>
</html>
"""


def predict(text: str) -> dict:
    math_result = solve_math_text(text)
    if math_result is not None:
        with STATE_LOCK:
            math_result["question"] = text
            MEMORY.append({"question": text, "label": math_result["label"], "confidence": 1.0})
            math_result["memory_size"] = len(MEMORY)
            math_result["memory_limit"] = MEMORY.maxlen
        return math_result

    start = time.perf_counter()
    ids = TOKENIZER.encode(text)
    input_ids = torch.tensor([ids], dtype=torch.long, device=DEVICE)
    mask = build_attention_mask(input_ids, TOKENIZER.pad_id)

    with STATE_LOCK, torch.inference_mode():
        logits = MODEL(input_ids, mask)
        probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()
        threshold = float(SETTINGS["min_confidence"])

    elapsed = max(time.perf_counter() - start, 1e-6)
    num_tokens = int(mask.sum().item()) or 1
    raw_label_id = int(max(range(len(probs)), key=lambda i: probs[i]))
    confidence = float(probs[raw_label_id])
    below_threshold = confidence < threshold
    # The threshold is an actual decision rule: uncertain predictions become
    # the explicit unsure class instead of merely displaying a warning.
    label_id = 2 if below_threshold else raw_label_id

    result = {
        "question": text,
        "label_id": label_id,
        "label": LABEL_NAMES[label_id],
        "raw_label_id": raw_label_id,
        "confidence": confidence,
        "below_threshold": below_threshold,
        "tokens_per_sec": num_tokens / elapsed,
        "probs": [
            {"id": i, "name": LABEL_NAMES[i], "prob": float(p)}
            for i, p in enumerate(probs)
        ],
    }
    with STATE_LOCK:
        MEMORY.append({"question": text, "label": result["label"], "confidence": confidence})
        result["memory_size"] = len(MEMORY)
        result["memory_limit"] = MEMORY.maxlen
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
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        return data if isinstance(data, dict) else {}

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/":
            self._send_bytes(HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/manifest.webmanifest":
            self._send_bytes(MANIFEST.encode("utf-8"), "application/manifest+json; charset=utf-8",
                             cache_control="public, max-age=3600")
        elif path == "/sw.js":
            self._send_bytes(SERVICE_WORKER.encode("utf-8"), "application/javascript; charset=utf-8",
                             cache_control="no-cache")
        elif path == "/icon.svg":
            self._send_bytes(ICON_SVG.encode("utf-8"), "image/svg+xml",
                             cache_control="public, max-age=86400")
        elif path == "/api/settings":
            with STATE_LOCK:
                payload = dict(SETTINGS)
                payload["memory_size"] = len(MEMORY)
                self._send_json(payload)
        elif path == "/api/memory":
            with STATE_LOCK:
                self._send_json({"memory": list(MEMORY)})
        else:
            self._send_json({"error": "Not found"}, status=404)

    def do_POST(self):
        global SETTINGS, MEMORY, MODEL, TOKENIZER, LABEL_NAMES, DEVICE
        try:
            data = self._read_json()
        except json.JSONDecodeError:
            self._send_json({"error": "Invalid JSON"}, status=400)
            return

        if self.path == "/api/chat":
            msg = str(data.get("message", "")).strip()
            if not msg:
                self._send_json({"error": "Empty message"}, status=400)
                return
            self._send_json(predict(msg))
        elif self.path == "/api/settings":
            try:
                with STATE_LOCK:
                    updated = dict(SETTINGS)
                    if "show_distribution" in data:
                        updated["show_distribution"] = bool(data["show_distribution"])
                    if "min_confidence" in data:
                        updated["min_confidence"] = max(0.0, min(1.0, float(data["min_confidence"])))
                    if "max_memory" in data:
                        updated["max_memory"] = max(1, min(100, int(data["max_memory"])))
                    if data.get("language") in ("tr", "en"):
                        updated["language"] = data["language"]
                    if data.get("device") in ("auto", "cpu", "cuda", "gpu"):
                        requested = "cuda" if data["device"] == "gpu" else data["device"]
                        new_device = resolve_device(requested)  # fail clearly when CUDA is unavailable
                        if str(new_device) != str(DEVICE):
                            new_model, new_tokenizer, new_labels = load_model(
                                str(MODEL_DIR), device=str(new_device)
                            )
                            MODEL, TOKENIZER, LABEL_NAMES = new_model, new_tokenizer, new_labels
                            DEVICE = str(new_device)
                        updated["device"] = requested
                    SETTINGS = updated
                    MEMORY = deque(MEMORY, maxlen=SETTINGS["max_memory"])
                    save_settings(SETTINGS)
                    response = dict(SETTINGS)
                    response["memory_size"] = len(MEMORY)
                self._send_json(response)
            except (TypeError, ValueError, OSError) as exc:
                self._send_json({"error": f"Invalid settings: {exc}"}, status=400)
        elif self.path == "/api/reset":
            with STATE_LOCK:
                MEMORY.clear()
            self._send_json({"ok": True})
        else:
            self._send_json({"error": "Not found"}, status=404)


def main():
    server = None
    bound_port = PORT
    for candidate in range(PORT, PORT + 20):
        try:
            server = ThreadingHTTPServer((HOST, candidate), Handler)
            bound_port = candidate
            break
        except OSError as exc:
            if candidate == PORT + 19:
                raise RuntimeError(f"Could not bind to any port in {PORT}-{candidate}: {exc}") from exc
            continue

    print(f"birdil Web UI running at http://{HOST}:{bound_port} (device: {DEVICE})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.server_close()


if __name__ == "__main__":
    main()
