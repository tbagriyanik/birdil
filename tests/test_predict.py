import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.predict import split_text_chunks


class ChunkingTests(unittest.TestCase):
    def test_short_text_is_single_chunk(self):
        self.assertEqual(split_text_chunks("Hava güzel mi?", 62), ["Hava güzel mi?"])

    def test_long_text_splits_on_word_boundaries(self):
        chunks = split_text_chunks("abc def ghi jkl", 10)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 10 for chunk in chunks))
        self.assertEqual(" ".join(chunks), "abc def ghi jkl")

    def test_long_word_is_hard_split(self):
        chunks = split_text_chunks("abcdefghijklmnop", 7)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 7 for chunk in chunks))
        self.assertEqual("".join(chunks), "abcdefghijklmnop")

    def test_empty_text(self):
        self.assertEqual(split_text_chunks("", 10), [""])


if __name__ == "__main__":
    unittest.main()