"""Optional web research shown when the classifier is unsure.

Uses the DuckDuckGo Lite endpoint so no API key is required. Every failure
mode (no network, blocked request, layout change) degrades to an empty list;
the caller simply shows nothing.
"""

import html
import re
import urllib.parse
import urllib.request

DDG_URL = "https://lite.duckduckgo.com/lite/"
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_ANCHOR_RE = re.compile(r"<a\b[^>]*>.*?</a>", re.DOTALL | re.IGNORECASE)
_OPEN_TAG_RE = re.compile(r"^<a\b[^>]*>", re.IGNORECASE)
_HREF_RE = re.compile(r'href\s*=\s*["\']([^"\']*)["\']', re.IGNORECASE)
_CLASS_RE = re.compile(r'class\s*=\s*["\']([^"\']*)["\']', re.IGNORECASE)
_SNIPPET_RE = re.compile(
    r'class\s*=\s*["\'][^"\']*result-snippet[^"\']*["\'][^>]*>(.*?)</td>',
    re.DOTALL | re.IGNORECASE)


def _clean(fragment: str) -> str:
    return _WS_RE.sub(" ", html.unescape(_TAG_RE.sub(" ", fragment))).strip()


def _result_url(href: str) -> str:
    href = html.unescape(href)
    if "uddg=" in href:
        params = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
        if params.get("uddg"):
            return params["uddg"][0]
    if href.startswith("//"):
        return "https:" + href
    return href


def web_research(query: str, max_results: int = 3,
                 timeout: float = 8.0) -> list:
    """Return up to ``max_results`` dicts with title/url/snippet, or []."""
    query = (query or "").strip()
    if not query:
        return []
    url = DDG_URL + "?" + urllib.parse.urlencode({"q": query})
    request = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
        "Accept-Language": "tr-TR,tr;q=0.9,en;q=0.8",
    })
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            page = response.read().decode("utf-8", "replace")
    except Exception:
        return []

    titles = []
    for match in _ANCHOR_RE.finditer(page):
        anchor = match.group(0)
        open_match = _OPEN_TAG_RE.match(anchor)
        if not open_match:
            continue
        opening = open_match.group(0)
        class_match = _CLASS_RE.search(opening)
        if not class_match or "result-link" not in class_match.group(1):
            continue
        inner = anchor[len(opening):-len("</a>")]
        href_match = _HREF_RE.search(opening)
        titles.append({
            "title": _clean(inner),
            "url": _result_url(href_match.group(1)) if href_match else "",
        })

    snippets = [_clean(m.group(1)) for m in _SNIPPET_RE.finditer(page)]

    results = []
    for index, item in enumerate(titles[:max_results]):
        if not item["title"]:
            continue
        results.append({
            "title": item["title"],
            "url": item["url"],
            "snippet": snippets[index] if index < len(snippets) else "",
        })
    return results
