"""FastAPI routes.

Every handler is ``async`` on purpose: synchronous handlers would run in a
thread pool, and inference has to stay on the main thread.
"""

import asyncio
import json
import os
import sys
try:
    import resource
except ImportError:  # Windows
    resource = None

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

from core.client_ip import client_ip
from core.memory_store import save_entries
from core.feedback_store import feedback_totals, save_feedback
from core.responses import get_varied_response

from . import model_service, sessions
from .config import (BODY_TIMEOUT_SECONDS, CLIENT_IP_HEADER, FEEDBACK_FILE,
                     MAX_BODY_BYTES,
                     MAX_MESSAGE_CHARS, MEMORY_FILE, REPORTS_DIR, STATIC_DIR)
from .rate_limit import rate_limited
from .research import queue_metrics, research_job_status
from .metrics import ab_summary, evaluation_summary, performance_history_svg

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

# URL -> (file in static/, media type, Cache-Control)
_STATIC = {
    "/": ("index.html", "text/html", "no-cache"),
    "/offline": ("offline.html", "text/html", "no-cache"),
    "/sw.js": ("sw.js", "application/javascript", "no-cache"),
    "/static/app.js": ("app.js", "application/javascript", "no-cache"),
    "/static/app.css": ("app.css", "text/css", "no-cache"),
    "/manifest.webmanifest": ("manifest.webmanifest",
                              "application/manifest+json",
                              "public, max-age=3600"),
    "/icon.svg": ("icon.svg", "image/svg+xml", "public, max-age=86400"),
    "/favicon.ico": ("icon.svg", "image/svg+xml", "public, max-age=86400"),
}


def _static_route(filename: str, media_type: str, cache_control: str):
    async def serve():
        return FileResponse(STATIC_DIR / filename, media_type=media_type,
                            headers={"Cache-Control": cache_control})
    return serve


for _url, _asset in _STATIC.items():
    app.add_api_route(_url, _static_route(*_asset), methods=["GET"])


@app.exception_handler(StarletteHTTPException)
async def _http_error(request: Request, exc: StarletteHTTPException):
    # Unknown page routes fall back to the SPA home page (index.html) so that
    # client-side routing works; API routes keep returning JSON errors.
    wants_html = "text/html" in request.headers.get("accept", "")
    if exc.status_code == 404 and wants_html and not request.url.path.startswith("/api/"):
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html",
                            headers={"Cache-Control": "no-cache"})
    return JSONResponse({"error": exc.detail}, status_code=exc.status_code)


def _session_id(request: Request) -> str:
    return sessions.valid_session_id(request.headers.get("X-Session-Id"))


async def _read_body(request: Request) -> bytes:
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_BODY_BYTES:
            raise HTTPException(413, "Request too large")
    return bytes(body)


async def _read_json(request: Request) -> dict:
    try:
        if int(request.headers.get("Content-Length") or 0) > MAX_BODY_BYTES:
            raise HTTPException(413, "Request too large")
        raw = await asyncio.wait_for(_read_body(request),
                                     BODY_TIMEOUT_SECONDS)
        data = json.loads(raw.decode("utf-8")) if raw else {}
    except HTTPException:
        raise
    except TimeoutError:
        raise HTTPException(408, "Request body timeout") from None
    except ValueError:  # includes JSON and UTF-8 decoding errors
        raise HTTPException(400, "Invalid JSON") from None
    except Exception:  # e.g. ClientDisconnect on aborted upload
        raise HTTPException(400, "Invalid JSON") from None
    return data if isinstance(data, dict) else {}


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


def _settings_payload(session_id: str) -> dict:
    payload = sessions.get_session_settings(session_id)
    tokenizer = model_service.TOKENIZER
    payload.update(
        device=model_service.DEVICE,
        memory_size=sessions.memory_size(session_id),
        model="small_lm" if model_service.MODEL is not None else None,
        model_version=model_service.MODEL_VERSION,
        tokenizer_length=tokenizer.max_len if tokenizer else None,
    )
    return payload


@app.get("/api/health")
async def health(request: Request):
    server = request.scope.get("server") or (None, None)
    try:
        if resource is None:
            raise OSError
        ru_maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports ru_maxrss in bytes; Linux reports kilobytes.
        divisor = 1024 * 1024 if sys.platform == "darwin" else 1024
        memory_mb = ru_maxrss / divisor
    except (AttributeError, OSError):
        memory_mb = None
    return {
        "ok": model_service.PREDICTOR is not None,
        "pid": os.getpid(),
        "port": server[1],
        "device": model_service.DEVICE,
        "model": "small_lm" if model_service.MODEL is not None else None,
        "model_status": "loaded" if model_service.PREDICTOR is not None else "unavailable",
        "queue": queue_metrics(),
        "memory": {"rss_mb": round(memory_mb, 1) if memory_mb is not None else None,
                   "sessions": len(sessions.SESSIONS)},
    }


@app.get("/api/model-metrics")
async def model_metrics():
    try:
        evaluations = evaluation_summary(REPORTS_DIR)
        ab = ab_summary(REPORTS_DIR)
    except OSError as exc:
        return JSONResponse(
            status_code=503,
            content={"model_version": model_service.MODEL_VERSION,
                     "evaluations": [],
                     "ab": {"baseline": None, "candidate": None, "delta": {}},
                     "error": f"Failed to read reports: {exc}"},
        )
    return {"model_version": model_service.MODEL_VERSION,
            "evaluations": evaluations,
            "ab": ab}


@app.get("/api/model-metrics/chart")
async def model_metrics_chart(metric: str = "accuracy"):
    if metric not in ("accuracy", "macro_f1"):
        raise HTTPException(400, "metric must be 'accuracy' or 'macro_f1'")
    svg = performance_history_svg(REPORTS_DIR, metric=metric)
    return Response(content=svg, media_type="image/svg+xml")


@app.get("/api/settings")
async def get_settings(request: Request):
    return _settings_payload(_session_id(request))


@app.post("/api/settings")
async def post_settings(request: Request):
    # "device" is deliberately ignored: it would change the shared model.
    data = await _read_json(request)
    session = _session_id(request)
    defaults = sessions.SETTINGS
    try:
        updated = dict(defaults)
        for key in ("force_prediction", "persistent_memory",
                    "web_research", "auto_copy"):
            if key in data:
                updated[key] = _setting_bool(data[key])
        if "min_confidence" in data:
            updated["min_confidence"] = max(
                0.0, min(1.0, float(data["min_confidence"])))
        if "max_memory" in data:
            updated["max_memory"] = max(1, min(100, int(data["max_memory"])))
        if data.get("language") in ("tr", "en"):
            updated["language"] = data["language"]
    except (TypeError, ValueError, OverflowError) as exc:
        raise HTTPException(400, f"Invalid settings: {exc}") from None
    sessions.save_global_settings(updated)
    if session:
        sessions.SESSION_SETTINGS.clear()
        sessions.get_context(session).resize(updated["max_memory"])
    return _settings_payload(session)


@app.get("/api/memory")
async def get_memory(request: Request):
    ctx = sessions.get_context(_session_id(request), create=False)
    label_ids = {"evet/yes": 0, "hayır/no": 1, "bilmiyorum/unsure": 2}
    memory = []
    for entry in (list(ctx.memory) if ctx is not None else []):
        item = dict(entry)
        item["answer"] = get_varied_response(
            label_ids.get(item.get("label"), 2), item.get("question", ""))
        memory.append(item)
    return {"memory": memory}


@app.get("/api/web_research")
async def get_web_research(request: Request, job_id: str = ""):
    job = research_job_status(job_id, _session_id(request))
    if job is None:
        raise HTTPException(404, "Unknown research job")
    payload = {"done": job["done"], "results": job["results"]}
    if job["done"]:
        payload["answer"] = job["answer"]
    return payload


@app.post("/api/feedback")
async def feedback(request: Request):
    peer = request.client.host if request.client else ""
    if rate_limited(client_ip(peer, request.headers, CLIENT_IP_HEADER)):
        raise HTTPException(429, "Rate limit exceeded")
    data = await _read_json(request)
    rating = data.get("rating")
    if rating not in ("positive", "negative"):
        raise HTTPException(400, "Rating must be positive or negative")
    session_id = _session_id(request) or sessions.valid_session_id(
        data.get("session_id")) or "anonymous"
    try:
        confidence = float(data.get("model_confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    label_id = data.get("model_label_id")
    # Treat feedback as evidence, not ground truth. A negative vote against a
    # high-confidence yes/no answer (or a positive vote on unsure) needs review.
    conflict = ((rating == "negative" and label_id in (0, 1)
                 and confidence >= 0.75)
                or (rating == "positive" and label_id == 2))
    data["model_confidence"] = confidence
    data["evaluation"] = "needs_review" if conflict else "consistent"
    save_feedback(FEEDBACK_FILE, session_id, data)
    totals = feedback_totals(FEEDBACK_FILE, data.get("question", ""))
    return {
        "ok": True,
        "warning": ("Bu geri bildirim model tahminiyle çelişiyor; lütfen "
                    "cevabı ayrıca doğrulayın.") if conflict else "",
        "totals": totals,
    }


@app.post("/api/chat")
async def chat(request: Request):
    data = await _read_json(request)
    peer = request.client.host if request.client else ""
    if rate_limited(client_ip(peer, request.headers, CLIENT_IP_HEADER)):
        raise HTTPException(429, "Rate limit exceeded")
    message = str(data.get("message", "")).strip()
    if not message:
        raise HTTPException(400, "Empty message")
    if len(message) > MAX_MESSAGE_CHARS:
        raise HTTPException(400, "Message too long")
    session_id = (_session_id(request)
                  or sessions.valid_session_id(data.get("session_id")))
    try:
        result = model_service.predict(message, session_id)
        result["feedback_totals"] = feedback_totals(FEEDBACK_FILE, message)
        return result
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from None
    except Exception:
        raise HTTPException(500, "Prediction failed") from None


@app.post("/api/reset")
async def reset(request: Request):
    await _read_json(request)
    session_id = _session_id(request)
    ctx = sessions.get_context(session_id, create=False)
    if ctx is not None:
        ctx.clear()
    # Clear persistent storage even when the in-memory context is gone
    # (e.g. after a restart), so a reset really starts from a clean slate.
    if sessions.get_session_settings(session_id).get("persistent_memory"):
        save_entries(MEMORY_FILE, sessions.memory_owner(session_id), [])
    return {"ok": True}
