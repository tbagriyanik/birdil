import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.normalize import normalize_text


class NormalizeTests(unittest.TestCase):
    def test_collapses_and_strips_whitespace(self):
        self.assertEqual(normalize_text("  Hava   güzel  mi?  "), "Hava güzel mi?")

    def test_nfkc_fullwidth(self):
        self.assertEqual(normalize_text("Ｈａｖａ"), "Hava")

    def test_curly_quotes_and_dashes(self):
        self.assertEqual(normalize_text("Hava \u201cgüzel\u201d \u2013 mi \u2014?"),
                         "Hava \"güzel\" - mi -?")

    def test_zero_width_and_nbsp_removed_or_flattened(self):
        self.assertEqual(normalize_text("Hava\u200bgüzel\u00a0mi?"), "Hava güzel mi?")

    def test_turkish_characters_preserved(self):
        self.assertEqual(normalize_text("İstanbul Çayı ğırşı ünü şu"), 
                         "İstanbul Çayı ğırşı ünü şu")

    def test_case_is_not_folded(self):
        self.assertEqual(normalize_text("HAVA"), "HAVA")


if __name__ == "__main__":
    unittest.main()