import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.context import ConversationContext
from core.pipeline import _check_conflict, UNSURE_LABEL_ID


class ConflictDetectionTests(unittest.TestCase):
    def test_no_conflict_when_memory_empty(self):
        ctx = ConversationContext(max_memory=10)
        conflict, reason = _check_conflict("Hava güzel mi?", 0, ctx)
        self.assertFalse(conflict)
        self.assertEqual(reason, "")

    def test_no_conflict_when_labels_match(self):
        ctx = ConversationContext(max_memory=10)
        ctx.remember("Hava güzel mi?", "evet/yes", 0.9)
        conflict, reason = _check_conflict("Hava güneşli mi?", 0, ctx)
        self.assertFalse(conflict)
        self.assertEqual(reason, "")

    def test_conflict_when_labels_opposite_and_keywords_overlap(self):
        ctx = ConversationContext(max_memory=10)
        ctx.remember("Hava güzel mi?", "evet/yes", 0.9)
        conflict, reason = _check_conflict("Hava bulutlu mu?", 1, ctx)
        self.assertTrue(conflict)
        self.assertIn("çelişiyor", reason.lower())
        self.assertIn("hava", reason.lower())

    def test_no_conflict_when_no_keyword_overlap(self):
        ctx = ConversationContext(max_memory=10)
        ctx.remember("Kapı açık mı?", "evet/yes", 0.9)
        conflict, reason = _check_conflict("Hava bulutlu mu?", 1, ctx)
        self.assertFalse(conflict)
        self.assertEqual(reason, "")

    def test_conflict_reason_mentions_previous_answer(self):
        ctx = ConversationContext(max_memory=10)
        ctx.remember("Telefonun var mı?", "evet/yes", 0.9)
        conflict, reason = _check_conflict("Telefonun yok mu?", 1, ctx)
        self.assertTrue(conflict)
        self.assertIn("evet/yes", reason)
        self.assertIn("Telefonun var mı?", reason)

    def test_unsure_label_never_conflicts(self):
        ctx = ConversationContext(max_memory=10)
        ctx.remember("Hava güzel mi?", "evet/yes", 0.9)
        conflict, reason = _check_conflict("Hava bulutlu mu?", UNSURE_LABEL_ID, ctx)
        self.assertFalse(conflict)
        self.assertEqual(reason, "")


if __name__ == "__main__":
    unittest.main()
