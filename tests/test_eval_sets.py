import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import TRAIN_DATA
from data.eval_sets import get_eval_sets

LABELS = {0, 1, 2}


class EvalSetTests(unittest.TestCase):
    def setUp(self):
        self.sets = get_eval_sets()
        self.train_keys = {text.strip().casefold() for text, _ in TRAIN_DATA}

    def test_sets_are_non_empty_and_labeled(self):
        for name, rows in self.sets.items():
            self.assertTrue(rows, name)
            for text, label, note in rows:
                self.assertTrue(text.strip(), (name, text))
                self.assertIn(label, LABELS, (name, text))
                self.assertTrue(note, (name, text))

    def test_no_duplicates_within_a_set(self):
        for name, rows in self.sets.items():
            keys = [text.strip().casefold() for text, _, _ in rows]
            self.assertEqual(len(keys), len(set(keys)), name)

    def test_no_exact_overlap_with_training(self):
        for name, rows in self.sets.items():
            overlap = [text for text, _, _ in rows
                       if text.strip().casefold() in self.train_keys]
            self.assertEqual(overlap, [], f"{name}: {overlap}")

    def test_every_class_has_examples(self):
        for name, rows in self.sets.items():
            labels = {label for _, label, _ in rows}
            self.assertEqual(labels, LABELS, name)


if __name__ == "__main__":
    unittest.main()