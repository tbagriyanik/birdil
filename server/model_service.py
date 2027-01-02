"""Model loading and prediction.

Importing this module loads the model. Inference must stay on the main
thread: torch segfaults in other threads on some builds. Calling ``predict``
from ``async`` request handlers keeps it there and queues requests one at a
time.
"""

import os

from core.context import ConversationContext
from core.memory_store import save_entries
from core.pipeline import Predictor, should_show_web_results
from core.web_research import cached_web_research, pick_web_answer
from model.small_lm import load_model, resolve_device
from model.versioning import read_version

from .config import MEMORY_FILE, MODEL_DIR
from .research import enqueue_research
from .sessions import (SETTINGS, get_context, get_session_settings,
                       memory_owner)

MODEL = TOKENIZER = LABEL_NAMES = None
DEVICE = "unavailable"
# The device is fixed at start-up: it is shared by every user of the server.
# BIRDIL_DEVICE overrides the persisted setting (useful for tests/CI).
try:
    DEVICE = str(resolve_device(
        os.environ.get("BIRDIL_DEVICE") or SETTINGS["device"]))
except (ValueError, RuntimeError):
    try:
        DEVICE = str(resolve_device("auto"))
    except (ValueError, RuntimeError):
        pass
if DEVICE != "unavailable":
    try:
        MODEL, TOKENIZER, LABEL_NAMES = load_model(str(MODEL_DIR),
                                                   device=DEVICE)
    except Exception as exc:  # keep the server up; /api/chat reports 503
        print(f"Model yüklenemedi / Model failed to load: {exc}")
        DEVICE = "unavailable"
PREDICTOR = (Predictor(MODEL, TOKENIZER, DEVICE, LABEL_NAMES)
             if MODEL is not None else None)
MODEL_VERSION = (read_version(str(MODEL_DIR)).get("version", "")
                 if MODEL is not None else "")


def predict(text: str, session_id: str = "") -> dict:
    if PREDICTOR is None:
        raise RuntimeError("Model yüklenemedi / Model is not loaded")
    if session_id:
        settings = get_session_settings(session_id)
        ctx = get_context(session_id)
    else:
        # No session ID: use a temporary context so that direct API callers
        # do not share memory with each other.
        settings = dict(SETTINGS)
        ctx = ConversationContext(max_memory=settings["max_memory"])
    result = PREDICTOR.predict(text, settings, context=ctx)
    if settings.get("persistent_memory"):
        save_entries(MEMORY_FILE, memory_owner(session_id), ctx.snapshot())
    if should_show_web_results(result, settings):
        result["web_searched"] = True
        # Serve cached results immediately; otherwise hand the network
        # request to the research worker so /api/chat stays fast.
        cached = cached_web_research(text)
        if cached is not None:
            result["web_results"] = cached
            answer = pick_web_answer(cached, text)
            if answer and result.get("label_id") == 2:
                result["web_answer"] = answer
                result["answer"] = answer
        else:
            result["web_job_id"] = enqueue_research(text, session_id)
    return result
