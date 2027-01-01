import os
import sys
import unicodedata
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import EVAL_DATA, TRAIN_DATA


class DatasetQualityTests(unittest.TestCase):
    def test_uncertainty_phrases_have_unsure_label(self):
        expected = {
            "I don't know": 2,
            "I don't know.": 2,
            "I do not know": 2,
            "I'm not sure": 2,
            "I am not sure": 2,
            "Bilmiyordum ki": 2,
        }
        examples = {
            unicodedata.normalize("NFKC", text).casefold(): label
            for text, label in TRAIN_DATA + EVAL_DATA
        }
        for text, label in expected.items():
            with self.subTest(text=text):
                self.assertEqual(examples[unicodedata.normalize("NFKC", text).casefold()], label)

    def test_negated_adjectives_have_consistent_polarity_labels(self):
        expected = {
            "Yanlış değil": 0,
            "İmkânsız değil": 0,
            "Kötü değil": 0,
            "Not wrong": 0,
            "Not impossible": 0,
            "Not bad": 0,
            "Incorrect": 1,
            "Impossible": 1,
            "Bad": 1,
        }
        examples = {
            unicodedata.normalize("NFKC", text).casefold(): label
            for text, label in TRAIN_DATA + EVAL_DATA
        }
        for text, label in expected.items():
            with self.subTest(text=text):
                self.assertEqual(examples[unicodedata.normalize("NFKC", text).casefold()], label)

    def test_train_and_eval_texts_are_disjoint(self):
        train_texts = {text.casefold() for text, _ in TRAIN_DATA}
        eval_texts = {text.casefold() for text, _ in EVAL_DATA}
        self.assertTrue(train_texts.isdisjoint(eval_texts))


if __name__ == "__main__":
    unittest.main()
