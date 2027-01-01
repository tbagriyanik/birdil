import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.web_research import _clean, _result_url, web_research


class WebResearchTests(unittest.TestCase):
    def test_clean_strips_tags_and_collapses_space(self):
        self.assertEqual(_clean("<b>Merhaba</b>   <i>dünya</i>"),
                         "Merhaba dünya")

    def test_result_url_decodes_uddg_redirect(self):
        href = ("//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fpage"
                "&rut=abc")
        self.assertEqual(_result_url(href), "https://example.com/page")

    def test_result_url_direct_link(self):
        self.assertEqual(_result_url("https://example.com"),
                         "https://example.com")

    def test_result_url_protocol_relative(self):
        self.assertEqual(_result_url("//example.com/x"),
                         "https://example.com/x")

    def test_empty_query_returns_empty(self):
        self.assertEqual(web_research("   "), [])


if __name__ == "__main__":
    unittest.main()
