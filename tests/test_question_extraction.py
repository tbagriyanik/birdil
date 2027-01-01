import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.context import ConversationContext
from core.pipeline import Predictor
from model.math_solver import expand_math_continuation
from model.predict import extract_primary_question
from model.small_lm import load_model


class PrimaryQuestionExtractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.tokenizer, cls.label_names = load_model(
            os.path.join(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__))), "runs", "small_lm"), device="cpu")
        cls.predictor = Predictor(cls.model, cls.tokenizer, "cpu", cls.label_names)
        cls.settings = {
            "show_distribution": True,
            "min_confidence": 0.0,
            "max_memory": 10,
            "language": "tr",
            "device": "cpu",
            "force_prediction": False,
            "web_research": False,
            "auto_copy": False,
            "persistent_memory": False,
        }

    def test_extracts_target_at_start_middle_and_end(self):
        filler_a = "Hava bugün çok güzel."
        filler_b = "Bu kitap çok faydalı ve okunabilir."
        filler_c = "Yarın sabah erken bir toplantı var."
        target = "Hava güzel mi?"
        cases = [
            f"{target} {filler_a} {filler_b}",
            f"{filler_a} {target} {filler_b}",
            f"{filler_a} {filler_b} {target}",
            f"{filler_a} {filler_b} {filler_c} {target}",
        ]
        for text in cases:
            with self.subTest(text=text[:60]):
                self.assertEqual(extract_primary_question(text), target)

    def test_short_multi_question_is_not_extracted(self):
        text = "Hava güzel mi? Su kaynar mı?"
        self.assertLess(len(text), 60)
        self.assertIsNone(extract_primary_question(text))

    def test_long_text_without_question_is_not_extracted(self):
        text = ("Hava bugün çok güzel. Bu kitap çok faydalı ve okunabilir. "
                "Yarın sabah erken bir toplantı var.")
        self.assertIsNone(extract_primary_question(text))

    def test_run_on_sentence_uses_last_question_clause(self):
        text = ("Hava bugün çok güzel ve sabah kuş sesleriyle birlikte "
                "çok güzel mi?")
        extracted = extract_primary_question(text)
        self.assertIsNotNone(extracted)
        self.assertIn("güzel mi?", extracted)
        self.assertIn("sabah kuş sesleriyle", extracted)

    def test_ignores_quoted_question_when_real_question_follows(self):
        text = ('Bir arkadaşım "Hava güzel mi?" diye sordu ve bunu anlattı. '
                'Asıl merak ettiğim, yarın yağmur yağacak mı?')
        self.assertEqual(extract_primary_question(text),
                         'Asıl merak ettiğim, yarın yağmur yağacak mı?')

    def test_chooses_question_candidate_over_trailing_question_in_context(self):
        text = ('Toplantının notlarını okudum. Sistem neden kapandı? '
                'Son paragrafta eski bir soru cümlesi vardı?')
        extracted = extract_primary_question(text)
        self.assertIn('Sistem neden kapandı?', extracted)

    def test_pipeline_uses_extracted_question_but_keeps_original(self):
        filler_a = "Hava bugün çok güzel."
        filler_b = "Bu kitap çok faydalı ve okunabilir."
        target = "Hava güzel mi?"
        long_text = f"{filler_a} {filler_b} {target}"
        result = self.predictor.predict(
            long_text, self.settings, context=ConversationContext())
        self.assertTrue(result["extracted_question_used"])
        self.assertEqual(result["extracted_question"], target)
        self.assertEqual(result["query"], target)
        self.assertEqual(result["question"], long_text)
        self.assertEqual(result["label_id"], 0)

    def test_pipeline_does_not_extract_short_multi_question(self):
        text = "Hava güzel mi? Su kaynar mı?"
        result = self.predictor.predict(
            text, self.settings, context=ConversationContext())
        self.assertFalse(result["extracted_question_used"])
        self.assertIsNone(result["extracted_question"])
        self.assertEqual(result["query"], text)

    def test_math_continuation_preserves_question_mark(self):
        self.assertEqual(
            expand_math_continuation("Hava güzel mi?"),
            ("Hava güzel mi?", False))
        self.assertEqual(expand_math_continuation("56+", "", ""), ("56+", True))
        self.assertEqual(
            expand_math_continuation("+6", "56+", ""),
            ("56+6", False))


if __name__ == "__main__":
    unittest.main()
