"""Guardrail against train/test semantic leakage.

Exact-match dedup misses template neighbours ("Bu güzel mi?" vs
"Bu güzel midir?"). This test caps the character 4-gram Jaccard similarity
between each held-out test item and its nearest same-label training item.

Thresholds:
- curated sets: 0.90 — items flagged "variant" in their note are exempt
  because adversarial spacing/case/typo probes are *meant* to sit on top of
  training templates.
- "long_real" set: 0.90 — long aggregator test texts must be genuinely held out.
- "user_curated" and "user_synthetic" sets: 0.90 — user phrasing must still
  be genuinely held out.
- internal TEST_DATA split: 0.95 — random split of 23k templated items makes
  punctuation-only neighbours ("...doing" vs "...doing?") unavoidable.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import TEST_DATA
from data.eval_sets import get_eval_sets
from data.similarity import audit, build_train_index

MAX_SIMILARITY = {
    "TEST_DATA": 0.95,
    "realistic": 0.90,
    "adversarial": 0.90,
    "long": 0.90,
    "long_real": 0.90,
    "user_curated": 0.90,
    "user_synthetic": 0.90,
}


class SimilarityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = build_train_index()

    def _assert_below(self, name, rows, limit):
        offenders = []
        for sim, text, nearest, note in audit(rows, self.index):
            if "variant" in note:
                continue
            if sim >= limit:
                offenders.append((sim, text, nearest))
        self.assertEqual(
            offenders, [],
            f"{name}: {len(offenders)} items too close to train, "
            f"worst={offenders[0] if offenders else None}")

    def test_heldout_test_split_similarity(self):
        self._assert_below(
            "TEST_DATA", [(t, label, "") for t, label in TEST_DATA],
            MAX_SIMILARITY["TEST_DATA"])

    def test_eval_sets_similarity(self):
        for name, rows in get_eval_sets().items():
            with self.subTest(set=name):
                self._assert_below(name, rows, MAX_SIMILARITY[name])


if __name__ == "__main__":
    unittest.main()
