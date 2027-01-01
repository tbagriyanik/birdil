import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.question_type import detect_question_type
from core.uncertainty import detect_live_data, detect_uncertainty


class QuestionTypeTests(unittest.TestCase):
    def test_live_data_wins_over_other_signals(self):
        self.assertEqual(detect_question_type("Dolar bugün kaç TL?"),
                         "live_data")
        self.assertEqual(detect_question_type("What is the weather today?"),
                         "live_data")

    def test_math_and_unit_detection(self):
        self.assertEqual(detect_question_type("2+2 kaç eder?"), "math")
        self.assertEqual(detect_question_type("Yüzde 20 indirim var mı?"),
                         "math")
        self.assertEqual(detect_question_type("2 km kaç metre?"), "unit")

    def test_text_analysis_detection(self):
        self.assertEqual(
            detect_question_type("'kitap' kelimesinin ilk harfi nedir?"),
            "text")
        self.assertEqual(detect_question_type("Is 'level' a palindrome?"),
                         "text")

    def test_open_yes_no_statement_unknown(self):
        self.assertEqual(detect_question_type("Türkiye'nin başkenti nerede?"),
                         "open")
        self.assertEqual(detect_question_type("Gökyüzü mavidir, değil mi?"),
                         "yes_no")
        self.assertEqual(detect_question_type("Bugün hava güzel."),
                         "statement")
        self.assertEqual(detect_question_type(""), "unknown")


class UncertaintyTests(unittest.TestCase):
    def test_live_data_patterns(self):
        self.assertTrue(detect_live_data("Dolar kuru kaç TL oldu?"))
        self.assertTrue(detect_live_data("Hava nasıl olacak yarın?"))
        self.assertTrue(detect_live_data("What is the bitcoin price?"))
        self.assertFalse(detect_live_data("Is the sky blue?"))

    def test_ambiguity_patterns(self):
        reason, needs_web = detect_uncertainty("Toplantı iptal olabilir mi?")
        self.assertIn("tr", reason)
        self.assertFalse(needs_web)
        reason, needs_web = detect_uncertainty("Yarın yağmur yağabilir mi?")
        self.assertIsNotNone(reason)
        self.assertFalse(needs_web)
        reason, needs_web = detect_uncertainty("Dolar düşer mi?")
        self.assertTrue(needs_web)

    def test_plain_questions_are_not_uncertain(self):
        self.assertIsNone(detect_uncertainty("Gökyüzü mavidir, değil mi?"))
        self.assertIsNone(detect_uncertainty("2+2 kaç eder?"))
        self.assertIsNone(detect_uncertainty(""))

    def test_ascii_turkish_and_open_prompts_are_uncertain(self):
        for text in ("ne yapalim?", "tahmin et", "fikrim yok",
                     "bilmiyorum", "emin degilim", "nasil yapilir?"):
            result = detect_uncertainty(text)
            self.assertIsNotNone(result, text)
            self.assertFalse(result[1], text)


if __name__ == "__main__":
    unittest.main()
