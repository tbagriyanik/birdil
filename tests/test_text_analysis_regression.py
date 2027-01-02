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

    def test_turkish_case_and_i_dot_distinction(self):
        tr_upper = solve_math_text("İstanbul kelimesinde kaç büyük harf var")
        self.assertIsNotNone(tr_upper)
        self.assertEqual(tr_upper["answer"], "1")

        tr_pos = solve_math_text("Işık 1. harfi")
        self.assertIsNotNone(tr_pos)
        self.assertEqual(tr_pos["answer"], "I")

        tr_pos_lower = solve_math_text("ışık 1. harfi")
        self.assertIsNotNone(tr_pos_lower)
        self.assertEqual(tr_pos_lower["answer"], "ı")

        tr_pos_dotted = solve_math_text("İzmir 1. harfi")
        self.assertIsNotNone(tr_pos_dotted)
        self.assertEqual(tr_pos_dotted["answer"], "İ")

    def test_quoted_words_and_punctuation(self):
        quoted = solve_math_text("'merhaba!' kelimesinde kaç harf var?")
        self.assertIsNotNone(quoted)
        self.assertEqual(quoted["answer"], "7")

        en_quoted = solve_math_text('how many letters are in "hello,"?')
        self.assertIsNotNone(en_quoted)
        self.assertEqual(en_quoted["answer"], "5")

    def test_empty_and_very_long_text(self):
        self.assertIsNone(solve_math_text(""))
        self.assertIsNone(solve_math_text("   "))

        long_word = "a" * 500
        long_result = solve_math_text(f"{long_word} kelimesinde kaç harf var")
        self.assertIsNotNone(long_result)
        self.assertEqual(long_result["answer"], "500")

    def test_multi_word_questions(self):
        tr_words = solve_math_text("'bugün hava çok güzel' cümlesinde kaç kelime var?")
        self.assertIsNotNone(tr_words)
        self.assertEqual(tr_words["answer"], "4")

        en_words = solve_math_text('how many words are in "hello world today"?')
        self.assertIsNotNone(en_words)
        self.assertEqual(en_words["answer"], "3")


if __name__ == "__main__":
    unittest.main()
