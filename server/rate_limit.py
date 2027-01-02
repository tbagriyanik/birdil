"""Sliding-window rate limit per client address."""

import time
from collections import deque

from .config import CHAT_RATE_LIMIT, CHAT_RATE_WINDOW, MAX_TRACKED_IPS

_rate_hits = {}


def rate_limited(ip: str) -> bool:
    """Return True when ``ip`` is over budget; otherwise record the hit."""
    now = time.monotonic()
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
