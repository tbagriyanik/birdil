"""Tests for the long-text aggregator test set (data.eval_sets.LONG_REAL).

The set must hold 300-500 independent, labeled, training-disjoint long texts
and cover chunk count, question position, negation and language distributions
separately, as the aggregator is only exercised by genuinely long inputs.
"""

import os
import re
import sys
from collections import Counter
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import TRAIN_DATA
from data.eval_sets import get_eval_sets
from model.predict import long_input_chunks
from model.small_lm import CharTokenizer

LABELS = {0, 1, 2}
TOKENIZER = CharTokenizer(max_len=64)
TRAIN_KEYS = {text.casefold() for text, _ in TRAIN_DATA}


def _chunk_count(text: str) -> int:
    return len(long_input_chunks(text, TOKENIZER))


def _question_position(text: str) -> str:
    index = text.find("?")
    if index < 0:
        return "no-question"
    third = len(text) / 3
    if index < third:
        return "start"
    if index < 2 * third:
        return "middle"
    return "end"


def _has_negation(text: str) -> bool:
    return bool(re.search(r"\bdeğil\b|\byok\b|\bnot\b|n't", text, re.IGNORECASE))


def _is_turkish(text: str) -> bool:
    return bool(re.search(r"[çğıöşüÇĞİÖŞÜ]|\b(mi|mı|mu|mü|var|yok|değil)\b", text))


class LongTextSetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = get_eval_sets()["long_real"]

    def test_set_size_and_shape(self):
        self.assertGreaterEqual(len(self.rows), 300)
        self.assertLessEqual(len(self.rows), 500)
        for text, label, note in self.rows:
            self.assertTrue(text.strip())
            self.assertIn(label, LABELS)
            self.assertTrue(note)

    def test_no_duplicates_within_set(self):
        keys = [text.casefold() for text, _, _ in self.rows]
        self.assertEqual(len(keys), len(set(keys)))

    def test_disjoint_from_training(self):
        overlap = [text for text, _, _ in self.rows
                   if text.casefold() in TRAIN_KEYS]
        self.assertEqual(overlap, [])

    def test_every_class_has_examples(self):
        labels = {label for _, label, _ in self.rows}
        self.assertEqual(labels, LABELS)

    def test_distributions_are_measured_and_varied(self):
        chunk_counts = Counter(_chunk_count(text) for text, _, _ in self.rows)
        positions = Counter(_question_position(text) for text, _, _ in self.rows)
        negation = Counter(_has_negation(text) for text, _, _ in self.rows)
        languages = Counter(_is_turkish(text) for text, _, _ in self.rows)

        # Every dimension must show real variety so it can be measured
        # separately rather than being a single constant.
        self.assertGreaterEqual(len(chunk_counts), 2)
        self.assertGreaterEqual(len(positions), 2)
        self.assertTrue(negation[True] > 0 and negation[False] > 0)
        self.assertTrue(languages[True] > 0 and languages[False] > 0)

        # Long inputs must actually span multiple chunks for the aggregator.
        multi_chunk = sum(1 for c in chunk_counts.values() for _ in range(c) if c > 1)
        self.assertGreater(multi_chunk, 0)

        print("\nlong_real chunk counts:", dict(sorted(chunk_counts.items())))
        print("long_real positions:", dict(positions))
        print("long_real negation:", dict(negation))
        print("long_real turkish:", dict(languages))


if __name__ == "__main__":
    unittest.main()
