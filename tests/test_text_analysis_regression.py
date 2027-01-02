import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.math_solver import solve_math_text


class TextAnalysisRegressionTests(unittest.TestCase):
    def test_turkish_letter_and_vowel_counts(self):
        result = solve_math_text("merhaba kelimesinde kaç harf var")
        self.assertIsNotNone(result)
        self.assertEqual(result["answer"], "7")

        vowels = solve_math_text("merhaba kelimesinde kaç sesli harf var")
        self.assertIsNotNone(vowels)
        self.assertEqual(vowels["answer"], "3")

        consonants = solve_math_text("merhaba kelimesinde kaç ünsüz harf var")
        self.assertIsNotNone(consonants)
        self.assertEqual(consonants["answer"], "4")

    def test_english_letter_and_vowel_counts(self):
        result = solve_math_text("how many letters are in hello?")
        self.assertIsNotNone(result)
        self.assertEqual(result["answer"], "5")

        vowels = solve_math_text("how many vowels are in hello?")
        self.assertIsNotNone(vowels)
        self.assertEqual(vowels["answer"], "2")

        consonants = solve_math_text("how many consonants are in hello?")
        self.assertIsNotNone(consonants)
        self.assertEqual(consonants["answer"], "3")

    def test_turkish_and_english_letter_position(self):
        tr_pos = solve_math_text("kalem 3. harfi")
        self.assertIsNotNone(tr_pos)
        self.assertEqual(tr_pos["answer"], "l")

        en_pos = solve_math_text("python 2nd letter")
        self.assertIsNotNone(en_pos)
        self.assertEqual(en_pos["answer"], "y")

        en_of = solve_math_text("4th letter of the word python")
        self.assertIsNotNone(en_of)
        self.assertEqual(en_of["answer"], "h")

    def test_out_of_range_letter_position(self):
        en_oob = solve_math_text("cat 10th letter")
        self.assertIsNotNone(en_oob)
        self.assertEqual(en_oob["answer"], "Not found")


if __name__ == "__main__":
    unittest.main()
