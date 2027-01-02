"""Background web research queue.

Lookups run in a dedicated worker thread so slow or timing-out network calls
never block the event loop. Finished jobs are kept briefly for clients to
poll via ``GET /api/web_research``.
"""

import threading
import time
import uuid
from queue import Full, Queue

from core.web_research import pick_web_answer, web_research

from .sessions import valid_session_id

RESEARCH_QUEUE_MAX = 64
RESEARCH_JOB_TTL = 120.0
RESEARCH_JOBS_MAX = 256
_queue = Queue(maxsize=RESEARCH_QUEUE_MAX)
_jobs = {}
_lock = threading.Lock()


def queue_metrics() -> dict:
    with _lock:
        return {
            "queued": _queue.qsize(),
            "active_or_pending": sum(not job.get("done") for job in _jobs.values()),
            "completed": sum(job.get("done", False) for job in _jobs.values()),
            "capacity": RESEARCH_QUEUE_MAX,
        }


def _worker():
    while True:
        job_id, query = _queue.get()
        try:
            try:
                results = web_research(query)
                answer = pick_web_answer(results, query)
            except Exception:
                results, answer = [], ""
            with _lock:
                owner = _jobs.get(job_id, {}).get("owner", "")
                _jobs[job_id] = {
                    "done": True,
                    "created": time.monotonic(),
                    "results": results,
                    "answer": answer,
                    "owner": owner,
                }
                while len(_jobs) > RESEARCH_JOBS_MAX:
                    del _jobs[min(_jobs, key=lambda k: _jobs[k]["created"])]
        finally:
            _queue.task_done()


def _prune(now: float) -> None:
    expired = [key for key, job in _jobs.items()
               if now - job["created"] > RESEARCH_JOB_TTL]
    for key in expired:
        del _jobs[key]


def enqueue_research(query: str, owner: str = "") -> str:
    """Queue a web lookup; return its job id (empty when the queue is full)."""
    with _lock:
        now = time.monotonic()
        _prune(now)
        # Random so that other clients cannot enumerate jobs.
        job_id = f"wr-{uuid.uuid4().hex}"
        _jobs[job_id] = {
            "done": False, "created": now, "results": [], "answer": "",
            "owner": valid_session_id(owner),
        }
    try:
        _queue.put_nowait((job_id, query))
    except Full:
        with _lock:
            _jobs.pop(job_id, None)
        return ""
    return job_id


def research_job_status(job_id: str, owner: str = "") -> dict | None:
    with _lock:
        _prune(time.monotonic())
        job = _jobs.get(job_id)
        if job is None:
            return None
        expected = job.get("owner", "")
        if expected and expected != valid_session_id(owner):
            return None
        return dict(job)


threading.Thread(target=_worker, name="birdil-web-research",
                 daemon=True).start()
