import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.context import ConversationContext
from core.memory_store import load_entries, save_entries
from core.references import resolve_followup


class ConversationContextTests(unittest.TestCase):
    def test_remember_tracks_last_question(self):
        ctx = ConversationContext(max_memory=5)
        ctx.remember("Hava güzel mi?", "evet/yes", 0.9)
        ctx.remember("Kapı açık mı?", "hayır/no", 0.8)
        self.assertEqual(ctx.last_question, "Kapı açık mı?")
        self.assertEqual(ctx.memory_size, 2)

    def test_snapshot_and_restore_roundtrip(self):
        ctx = ConversationContext(max_memory=3)
        ctx.remember("Soru 1?", "evet/yes", 0.9)
        ctx.remember("Soru 2?", "hayır/no", 0.7)
        ctx.remember("Soru 3?", "bilmiyorum/unsure", 0.5)
        ctx.remember("Soru 4?", "evet/yes", 0.6)
        snapshot = ctx.snapshot()

        other = ConversationContext(max_memory=3)
        loaded = other.restore(snapshot)
        self.assertEqual(loaded, 3)  # capped by max_memory
        self.assertEqual(other.memory_size, 3)
        self.assertEqual(other.last_question, "Soru 4?")
        self.assertEqual(other.memory[-1]["confidence"], 0.6)


class MemoryStoreTests(unittest.TestCase):
    def test_save_and_load_entries_per_owner(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "memory.json")
            entries = [
                {"question": "Hava güzel mi?", "label": "evet/yes", "confidence": 0.9},
                {"question": "Kapı açık mı?", "label": "hayır/no", "confidence": 0.8},
            ]
            save_entries(path, "cli", entries)
            save_entries(path, "session-a", entries[:1])

            self.assertEqual(load_entries(path, "cli"), entries)
            self.assertEqual(load_entries(path, "session-a"), entries[:1])
            self.assertEqual(load_entries(path, "missing"), [])

    def test_load_ignores_corrupt_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "memory.json")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("{not json")
            self.assertEqual(load_entries(path, "cli"), [])


class ReferenceResolutionTests(unittest.TestCase):
    def _context_with(self, question):
        ctx = ConversationContext()
        ctx.remember(question, "evet/yes", 0.9)
        return ctx

    def test_turkish_ya_followup(self):
        ctx = self._context_with("Hava güzel mi?")
        resolved = resolve_followup("ya yarın?", ctx)
        self.assertEqual(resolved, "yarın hava güzel mi?")

    def test_turkish_ya_followup_harmonized_particle(self):
        ctx = self._context_with("Kapı açık mı?")
        resolved = resolve_followup("ya pencere?", ctx)
        self.assertEqual(resolved, "pencere kapı açık mı?")

    def test_english_what_about_followup(self):
        ctx = self._context_with("Is the sky blue?")
        resolved = resolve_followup("what about tomorrow?", ctx)
        self.assertEqual(resolved.lower(), "is tomorrow the sky blue?")

    def test_negation_followup(self):
        ctx = self._context_with("Hava güzel mi?")
        self.assertEqual(resolve_followup("tersi?", ctx), "hava güzel değil mi?")
        self.assertEqual(resolve_followup("onun tersi?", ctx), "hava güzel değil mi?")

    def test_pronoun_only_repeats_previous(self):
        ctx = self._context_with("Hava güzel mi?")
        self.assertEqual(resolve_followup("ya o?", ctx), "Hava güzel mi?")
        self.assertEqual(resolve_followup("peki ya?", ctx), "Hava güzel mi?")

    def test_non_followup_returns_none(self):
        ctx = self._context_with("Hava güzel mi?")
        self.assertIsNone(resolve_followup("hava nasıl?", ctx))
        self.assertIsNone(resolve_followup("2+2 kaç?", ctx))

    def test_no_previous_question_returns_none(self):
        self.assertIsNone(resolve_followup("ya yarın?", ConversationContext()))


if __name__ == "__main__":
    unittest.main()
