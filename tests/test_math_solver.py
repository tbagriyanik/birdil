import os
import sys
import unittest
import math

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.math_solver import solve_math_text


class MathSolverTests(unittest.TestCase):
    def test_turkish_home_page_example_is_answered(self):
        result = solve_math_text("2+2 = 4 midir?")
        self.assertIsNotNone(result)
        self.assertEqual(result["label_id"], 0)
        self.assertEqual(result["reason"], "4 = 4")
        self.assertEqual([item["prob"] for item in result["probs"]], [1.0, 0.0, 0.0])

    def test_partial_turkish_question_particle_is_answered(self):
        result = solve_math_text("2+2 = 4 m")
        self.assertIsNotNone(result)
        self.assertEqual(result["label_id"], 0)

    def test_incorrect_arithmetic_statement_returns_no(self):
        result = solve_math_text("2+2 = 5 midir?")
        self.assertIsNotNone(result)
        self.assertEqual(result["label_id"], 1)
        self.assertEqual(result["reason"], "4 ≠ 5")

    def test_open_ended_arithmetic_question_returns_calculated_value(self):
        result = solve_math_text("2-3 kaç olabilir")
        self.assertIsNotNone(result)
        self.assertTrue(result["math_result"])
        self.assertEqual(result["answer"], "-1")
        self.assertEqual(result["reason"], "-1")
        self.assertEqual(result["tokens_per_sec"], 0.0)

    def test_supported_scientific_functions_and_constants(self):
        cases = {
            "sin(pi / 2) kaç": 1.0,
            "sqrt(9) kaç": 3.0,
            "round(2.718, 2) kaç": 2.72,
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                result = solve_math_text(text)
                self.assertIsNotNone(result)
                self.assertTrue(math.isclose(float(result["answer"]), expected))

    def test_function_comparison_returns_yes_or_no(self):
        result = solve_math_text("cos(0) = 1")
        self.assertIsNotNone(result)
        self.assertEqual(result["label_id"], 0)
        self.assertEqual(result["yes_no_answer"], "Evet")

    def test_random_returns_a_value_in_the_requested_range(self):
        result = solve_math_text("random(2, 5) kaç")
        self.assertIsNotNone(result)
        self.assertTrue(2 <= float(result["answer"]) <= 5)

    def test_unapproved_python_calls_are_not_executed(self):
        result = solve_math_text("__import__('os').system('echo unsafe')")
        self.assertEqual(result["label_id"], 2)
        self.assertEqual(result["answer"], "Hesaplanamadı")

    def test_turkish_word_letter_count(self):
        result = solve_math_text("merhaba kelimesinde kaç harf var?")
        self.assertEqual(result["answer"], "7")
        self.assertEqual(result["details"]["letter_count"], 7)
        self.assertEqual(result["details"]["counted_letters"], list("merhaba"))

    def test_word_vowel_count_and_indexed_letter(self):
        vowels = solve_math_text("merhaba kelimesinde kaç sesli harf var?")
        letter = solve_math_text("merhaba 3. harfi")
        self.assertEqual(vowels["answer"], "3")
        self.assertEqual(letter["answer"], "r")

    def test_english_letter_count_and_position(self):
        count = solve_math_text("How many letters are in hello?")
        letter = solve_math_text("hello 2nd letter")
        self.assertEqual(count["answer"], "5")
        self.assertEqual(letter["answer"], "e")

    def test_unit_conversion_and_science_formula(self):
        conversion = solve_math_text("2 km kaç metre?")
        speed = solve_math_text("100 m / 20 s")
        english_conversion = solve_math_text("2 kilometers to meters")
        self.assertEqual(conversion["answer"], "2000")
        self.assertEqual(speed["answer"], "5 m/s")
        self.assertEqual(english_conversion["answer"], "2000")

    def test_word_answers_use_positive_label_and_mark_value_as_result(self):
        result = solve_math_text("merhaba kelimesinde kaç harf var?")
        self.assertEqual(result["label_id"], 0)
        self.assertEqual(result["display_label"], "Evet")
        self.assertTrue(result["answer_is_result"])
        self.assertEqual(result["answer_type"], "text")



if __name__ == "__main__":
    unittest.main()
