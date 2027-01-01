import os
import sys
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.web_research import (
    _clean, _result_url, cached_web_research, clear_cache, pick_web_answer,
    web_research,
)

_RESULT_PAGE = (
    "<a rel='nofollow' href='//duckduckgo.com/l/?uddg=https%3A%2F%2F"
    "example.com%2Fa&rut=1' class='result-link'>Example <b>Title</b></a>"
    "<td class='result-snippet'>Example <b>snippet</b> text</td>"
)


class _FakeResponse:
    def __init__(self, body: str):
        self._body = body.encode("utf-8")

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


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

    @mock.patch("core.web_research.urllib.request.urlopen")
    def test_posts_query_and_parses_results(self, mock_urlopen):
        mock_urlopen.return_value = _FakeResponse(_RESULT_PAGE)
        results = web_research("hava nasıl")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["title"], "Example Title")
        self.assertEqual(results[0]["url"], "https://example.com/a")
        self.assertEqual(results[0]["snippet"], "Example snippet text")
        request = mock_urlopen.call_args[0][0]
        self.assertEqual(request.get_method(), "POST")
        self.assertIn(b"q=hava+nas%C4%B1l", request.data)

    @mock.patch("core.web_research.urllib.request.urlopen")
    def test_retries_after_empty_or_failed_attempt(self, mock_urlopen):
        mock_urlopen.side_effect = [
            _FakeResponse("<html>challenge</html>"),
            _FakeResponse(_RESULT_PAGE),
        ]
        results = web_research("hava nasıl")
        self.assertEqual(len(results), 1)
        self.assertEqual(mock_urlopen.call_count, 2)

    @mock.patch("core.web_research.urllib.request.urlopen")
    def test_returns_empty_after_all_attempts_fail(self, mock_urlopen):
        mock_urlopen.side_effect = OSError("offline")
        self.assertEqual(web_research("hava nasıl"), [])
        self.assertGreaterEqual(mock_urlopen.call_count, 2)

    @mock.patch("core.web_research.urllib.request.urlopen")
    def test_capital_lookup_returns_short_answer(self, mock_urlopen):
        mock_urlopen.side_effect = [
            _FakeResponse("<html>challenge</html>"),
            _FakeResponse("<html>challenge</html>"),
            _FakeResponse('{"entities":{"Q43":{"claims":{"P36":['
                          '{"mainsnak":{"datavalue":{"value":{"id":"Q3640"}}}}]}}}}'),
            _FakeResponse('{"entities":{"Q3640":{"labels":{"tr":{"value":"Ankara"}}}}}'),
        ]
        results = web_research("türkiye başkenti")
        self.assertEqual(results, [{"title": "Ankara", "url": "", "snippet": "Ankara"}])
        self.assertEqual(pick_web_answer(results, "türkiye başkenti"), "Ankara")

    def setUp(self):
        clear_cache()

    def tearDown(self):
        clear_cache()

    @mock.patch("core.web_research.urllib.request.urlopen")
    def test_short_cache_avoids_repeat_network_calls(self, mock_urlopen):
        mock_urlopen.return_value = _FakeResponse(_RESULT_PAGE)
        first = web_research("capital of france")
        self.assertEqual(first, web_research("CAPITAL OF FRANCE"))
        self.assertEqual(first, cached_web_research("capital of france"))
        self.assertEqual(mock_urlopen.call_count, 1)

    @mock.patch("core.web_research.urllib.request.urlopen")
    def test_timeout_is_clamped_and_total_budget_bounded(self, mock_urlopen):
        def slow(_req, timeout):
            self.assertLessEqual(timeout, 5.0)
            raise OSError("timed out")

        mock_urlopen.side_effect = slow
        start = time.monotonic()
        self.assertEqual(web_research("hava nasıl", timeout=60.0), [])
        self.assertLess(time.monotonic() - start, 3.0)


if __name__ == "__main__":
    unittest.main()
