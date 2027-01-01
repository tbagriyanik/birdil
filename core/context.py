"""Conversation state shared by the CLI and web frontends.

Holds the recent Q&A memory plus the pending multi-step math expression
state, so both frontends resume expressions identically. ``last_question``
keeps the most recent (reference-resolved) question so follow-ups like
"ya yarın?" can be rewritten against it.
"""

from collections import deque


class ConversationContext:
    def __init__(self, max_memory: int = 10):
        self.max_memory = max(1, int(max_memory))
        self.memory = deque(maxlen=self.max_memory)
        self.pending_math = ""
        self.last_math_result = ""

    def clear(self):
        self.memory.clear()
        self.pending_math = ""
        self.last_math_result = ""

    def resize(self, max_memory: int):
        self.max_memory = max(1, int(max_memory))
        self.memory = deque(self.memory, maxlen=self.max_memory)

    def remember(self, question: str, label: str, confidence: float):
        self.memory.append({
            "question": question,
            "label": label,
            "confidence": float(confidence),
        })

    @property
    def memory_size(self) -> int:
        return len(self.memory)

    @property
    def memory_limit(self) -> int:
        return self.memory.maxlen

    @property
    def last_question(self) -> str:
        if not self.memory:
            return ""
        return str(self.memory[-1].get("question", "") or "")

    @property
    def last_entry(self):
        return self.memory[-1] if self.memory else None

    def snapshot(self) -> list:
        """Serializable copy of the memory entries (oldest first)."""
        return [dict(entry) for entry in self.memory]

    def restore(self, entries) -> int:
        """Replace memory with persisted ``entries``; returns loaded count."""
        self.memory.clear()
        loaded = 0
        for entry in list(entries or [])[-self.max_memory:]:
            if not isinstance(entry, dict) or "question" not in entry:
                continue
            try:
                confidence = float(entry.get("confidence", 0.0) or 0.0)
            except (TypeError, ValueError):
                confidence = 0.0
            self.remember(str(entry["question"]),
                          str(entry.get("label", "")), confidence)
            loaded += 1
        return loaded
