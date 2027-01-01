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

    def test_trig_degrees_with_pi_as_radian_expression(self):
        result = solve_math_text("sin(90) = 1 mi")
        self.assertIsNotNone(result)
        self.assertEqual(result["label_id"], 0)
        self.assertEqual(result["reason"], "1 = 1")

        result = solve_math_text("sin(90 derece) = 1")
        self.assertIsNotNone(result)
        self.assertEqual(result["label_id"], 0)

        result = solve_math_text("sin(pi / 2) kaç")
        self.assertIsNotNone(result)
        self.assertTrue(math.isclose(float(result["answer"]), 1.0))

        result = solve_math_text("sin(1.5708)")
        self.assertIsNotNone(result)
        self.assertTrue(math.isclose(float(result["answer"]),
                                     math.sin(math.radians(1.5708)),
                                     abs_tol=1e-6))

        result = solve_math_text("cos(0) = 0 mi")
        self.assertIsNotNone(result)
        self.assertEqual(result["label_id"], 1)
        self.assertEqual(result["reason"], "1 ≠ 0")

    def test_claim_suffix_flips_negated_statements(self):
        cases = [
            ("2+2=4 dogru mu", 0, False),
            ("2+2=4 doğru", 0, False),
            ("5*5=25 degil mi", 1, True),
            ("5*5=25 değil mi", 1, True),
            ("2+2=5 dogru mu", 1, False),
            ("5*5=26 degil mi", 0, True),
            ("2+2=4 degil mi", 1, True),
        ]
        for text, expected_label, expected_negated in cases:
            with self.subTest(text=text):
                result = solve_math_text(text)
                self.assertIsNotNone(result)
                self.assertEqual(result["label_id"], expected_label)
                self.assertEqual(result["details"]["claim_negated"],
                                 expected_negated)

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

    def test_fraction_expressions_return_exact_fractions(self):
        result = solve_math_text("3/4 + 1/2 kaç")
        self.assertEqual(result["answer"], "5/4")
        self.assertAlmostEqual(result["details"]["decimal"], 1.25)
        mixed = solve_math_text("1 1/2 + 2 1/4 kaç eder")
        self.assertEqual(mixed["answer"], "15/4")
        improper = solve_math_text("10/4 kaç")
        self.assertEqual(improper["answer"], "5/2")

    def test_linear_and_quadratic_equations_are_solved(self):
        linear = solve_math_text("2x + 3 = 7")
        self.assertEqual(linear["answer"], "x = 2")
        quadratic = solve_math_text("x^2 - 5x + 6 = 0")
        self.assertEqual(quadratic["details"]["roots"], [2.0, 3.0])
        both_sides = solve_math_text("5x - 2 = 3x + 4")
        self.assertEqual(both_sides["answer"], "x = 3")
        no_real = solve_math_text("x^2 + 1 = 0")
        self.assertEqual(no_real["answer"], "Gerçek kök yok")

    def test_percent_questions(self):
        of = solve_math_text("150'nin yüzde 20'si kaç eder?")
        self.assertEqual(of["answer"], "30")
        base = solve_math_text("yüzde 20 si 150 olan sayı kaçtır")
        self.assertEqual(base["answer"], "750")
        ratio = solve_math_text("50, 200'ün yüzde kaçı?")
        self.assertEqual(ratio["answer"], "25%")
        english = solve_math_text("what is 20 percent of 150")
        self.assertEqual(english["answer"], "30")

    def test_simple_and_compound_interest(self):
        simple = solve_math_text("1000 tl'nin yüzde 20 ile 2 yıllık faizi kaçtır?")
        self.assertEqual(simple["answer"], "400")
        self.assertAlmostEqual(simple["details"]["total"], 1400)
        compound = solve_math_text("1000 tl nin yüzde 20 ile 3 yıllık bileşik faizi")
        self.assertEqual(compound["answer"], "728")

    def test_extended_unit_conversions(self):
        area = solve_math_text("3 kilometrekare kaç metrekare")
        self.assertEqual(area["answer"], "3000000")
        speed = solve_math_text("90 km/h kaç m/s")
        self.assertEqual(speed["answer"], "25")
        mass = solve_math_text("1 ton kaç kilogram")
        self.assertEqual(mass["answer"], "1000")
        time = solve_math_text("2 gün kaç saat")
        self.assertEqual(time["answer"], "48")

    def test_temperature_conversion(self):
        result = solve_math_text("25 santigrat kaç fahrenheit")
        self.assertEqual(result["answer"], "77 °F")
        kelvin = solve_math_text("0 santigrat kaç kelvin")
        self.assertEqual(kelvin["answer"], "273.15 K")

    def test_geometry_formulas(self):
        rectangle = solve_math_text("kenarları 3 ve 4 olan dikdörtgenin alanı kaçtır?")
        self.assertEqual(rectangle["answer"], "12")
        circle = solve_math_text("yarıçapı 5 olan dairenin alanı nedir")
        self.assertAlmostEqual(float(circle["answer"]), math.pi * 25, places=6)
        square = solve_math_text("kenarı 6 olan karenin çevresi kaçtır")
        self.assertEqual(square["answer"], "24")
        triangle = solve_math_text("tabanı 10 yüksekliği 5 olan üçgenin alanı")
        self.assertEqual(triangle["answer"], "25")
        diameter = solve_math_text("çapı 10 olan dairenin alanı")
        self.assertAlmostEqual(float(diameter["answer"]), math.pi * 25, places=6)

    def test_physics_formulas(self):
        force = solve_math_text("5 kg kütleli cisim 2 m/s² ivme ile hareket ederse kuvvet kaç newton?")
        self.assertEqual(force["answer"], "10 N")
        current = solve_math_text("12 voltluk devrede 4 ohm direnç varsa akım kaç amper?")
        self.assertEqual(current["answer"], "3 A")
        work = solve_math_text("10 newton kuvvet 5 metre yol uygularsa iş kaç joule?")
        self.assertEqual(work["answer"], "50 J")
        hypotenuse = solve_math_text("dik kenarları 3 ve 4 olan dik üçgenin hipotenüsü kaçtır?")
        self.assertEqual(hypotenuse["answer"], "5")


    def test_number_list_aggregates(self):
        average = solve_math_text("3, 5 ve 7 sayılarının ortalaması kaçtır?")
        self.assertEqual(average["answer"], "5")
        total = solve_math_text("4, 8, 15, 16, 23 ve 42 sayılarının toplamı kaçtır?")
        self.assertEqual(total["answer"], "108")
        difference = solve_math_text("10 ile 4 arasındaki fark kaçtır?")
        self.assertEqual(difference["answer"], "6")
        product = solve_math_text("2, 3 ve 4 sayılarının çarpımı kaçtır?")
        self.assertEqual(product["answer"], "24")
        largest = solve_math_text("7, 2, 9 ve 4 sayılarının en büyüğü kaçtır?")
        self.assertEqual(largest["answer"], "9")
        median = solve_math_text("3, 1, 4, 2 ve 5 sayılarının ortancası kaçtır?")
        self.assertEqual(median["answer"], "3")
        claim = solve_math_text("3, 5 ve 7 sayılarının ortalaması 5 midir?")
        self.assertEqual(claim["label_id"], 0)
        wrong = solve_math_text("3, 5 ve 7 sayılarının ortalaması 6 midir?")
        self.assertEqual(wrong["label_id"], 1)

    def test_multiplication_accepts_x_and_spaced_dot(self):
        for expression in ("6 x 7", "6X7", "6 . 7"):
            with self.subTest(expression=expression):
                result = solve_math_text(expression)
                self.assertIsNotNone(result)
                self.assertEqual(result["answer"], "42")

    def test_division_by_zero_returns_clear_error(self):
        for expression in ("5 / 0", "0 / 0"):
            with self.subTest(expression=expression):
                result = solve_math_text(expression)
                self.assertEqual(result["details"]["error"], "division_by_zero")
                self.assertIn("Sıfıra bölme", result["answer"])

    def test_trigonometric_numeric_angles_are_degrees(self):
        result = solve_math_text("sin(30)")
        self.assertAlmostEqual(float(result["answer"]), 0.5, places=6)

    def test_math_constants_pi_and_e(self):
        self.assertAlmostEqual(float(solve_math_text("pi")["answer"]), math.pi, places=5)
        self.assertAlmostEqual(float(solve_math_text("2*pi")["answer"]), 2 * math.pi, places=5)
        self.assertAlmostEqual(float(solve_math_text("e^1")["answer"]), math.e, places=5)
        result = solve_math_text("cos(60.0)")
        self.assertAlmostEqual(float(result["answer"]), 0.5, places=6)

    def test_number_properties(self):
        square = solve_math_text("7'nin karesi kaçtır?")
        self.assertEqual(square["answer"], "49")
        cube = solve_math_text("3'ün küpü kaçtır?")
        self.assertEqual(cube["answer"], "27")
        root = solve_math_text("144'ün karekökü kaçtır?")
        self.assertEqual(root["answer"], "12")
        factorial = solve_math_text("5'in faktöriyeli kaçtır?")
        self.assertEqual(factorial["answer"], "120")
        half = solve_math_text("100'ün yarısı kaçtır?")
        self.assertEqual(half["answer"], "50")
        third = solve_math_text("90'ın üçte biri kaçtır?")
        self.assertEqual(third["answer"], "30")
        gcd = solve_math_text("12 ve 18'in EBOB'u kaçtır?")
        self.assertEqual(gcd["answer"], "6")
        lcm = solve_math_text("4 ve 6'nın EKOK'u kaçtır?")
        self.assertEqual(lcm["answer"], "12")
        prop_claim = solve_math_text("7'nin karesi 49 midir?")
        self.assertEqual(prop_claim["label_id"], 0)
        prop_wrong = solve_math_text("7'nin karesi 48 midir?")
        self.assertEqual(prop_wrong["label_id"], 1)

    def test_ratio_discount_and_time(self):
        prop = solve_math_text("2:3 = 4:x kaçtır?")
        self.assertEqual(prop["answer"], "6")
        share = solve_math_text("100 TL'yi 2:3 oranında paylaş")
        self.assertIn("40", share["answer"])
        self.assertIn("60", share["answer"])
        discount = solve_math_text("200 TL'ye %20 indirim uygulanırsa fiyat kaç olur?")
        self.assertEqual(discount["answer"], "160")
        increase = solve_math_text("150'ye %10 zam gelirse yeni fiyat kaç olur?")
        self.assertEqual(increase["answer"], "165")
        diff = solve_math_text("14:30 ile 16:45 arasında kaç dakika var?")
        self.assertIn("135", diff["answer"])
        later = solve_math_text("14:30'dan 45 dakika sonra saat kaç olur?")
        self.assertEqual(later["answer"], "15:15")
        earlier = solve_math_text("14:30'dan 2 saat önce saat kaç olur?")
        self.assertEqual(earlier["answer"], "12:30")

    def test_text_analysis(self):
        words = solve_math_text("'merhaba dünya bugün' kaç kelime içeriyor?")
        self.assertEqual(words["answer"], "3")
        first = solve_math_text("'kitap' kelimesinin ilk harfi nedir?")
        self.assertEqual(first["answer"], "k")
        last = solve_math_text("'kitap' kelimesinin son harfi nedir?")
        self.assertEqual(last["answer"], "p")
        freq = solve_math_text("'merhaba' kelimesinde 'a' harfi kaç kez geçiyor?")
        self.assertEqual(freq["answer"], "2")
        contains = solve_math_text("'merhaba' kelimesinde 'x' harfi var mı?")
        self.assertEqual(contains["label_id"], 1)
        contains_yes = solve_math_text("'merhaba' kelimesinde 'r' harfi var mı?")
        self.assertEqual(contains_yes["label_id"], 0)
        reversed_word = solve_math_text("'kitap' kelimesini ters çevir")
        self.assertEqual(reversed_word["answer"], "patik")
        palindrome = solve_math_text("'level' palindrom mu?")
        self.assertEqual(palindrome["label_id"], 0)
        not_palindrome = solve_math_text("'kitap' palindrom mu?")
        self.assertEqual(not_palindrome["label_id"], 1)


if __name__ == "__main__":
    unittest.main()
