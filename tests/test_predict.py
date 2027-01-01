import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.predict import (_context_tail, long_input_chunks,
                           split_text_chunks)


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

    def test_sentences_stay_intact(self):
        text = ("Bugün hava çok güzeldi. Yarın da güzel olacak gibi "
                "görünüyor. Peki yarın hava güzel mi?")
        chunks = split_text_chunks(text, 40)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 40 for chunk in chunks))
        # The final question must land in the last chunk.
        self.assertTrue(chunks[-1].endswith("güzel mi?"))

    def test_oversized_sentence_falls_back_to_words(self):
        sentence = "kelime " * 20 + "mi?"
        chunks = split_text_chunks(sentence.strip(), 30)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 30 for chunk in chunks))
        self.assertTrue(chunks[-1].endswith("mi?"))


class ContextTests(unittest.TestCase):
    def test_context_tail_trims_to_word_boundary(self):
        text = "bir iki uc dort bes alti yedi sekiz"
        tail = _context_tail(text, 20)
        self.assertFalse(tail.startswith(" "))
        self.assertTrue(text.endswith(tail))

    def test_context_tail_empty_when_disabled(self):
        self.assertEqual(_context_tail("herhangi bir metin", 0), "")

    def test_long_input_chunks_add_context_prefix(self):
        from model.small_lm import CharTokenizer
        tokenizer = CharTokenizer(max_len=64)
        text = ("Bu çok uzun bir giriş cümlesidir ve birkaç cümleden "
                "oluşur. İkinci cümle de burada duruyor. Son olarak "
                "asıl soru geliyor: Ankara Türkiye'nin başkenti mi?")
        pairs = long_input_chunks(text, tokenizer)
        self.assertGreater(len(pairs), 1)
        for content, model_input in pairs[1:]:
            self.assertTrue(model_input.endswith(content))
            self.assertLess(len(model_input), 64)
            self.assertNotEqual(model_input, content)

    def test_short_input_has_single_pair(self):
        from model.small_lm import CharTokenizer
        tokenizer = CharTokenizer(max_len=64)
        pairs = long_input_chunks("Hava güzel mi?", tokenizer)
        self.assertEqual(pairs, [("Hava güzel mi?", "Hava güzel mi?")])


if __name__ == "__main__":
    unittest.main()
