"""Optional web research shown when the classifier is unsure.

Uses the DuckDuckGo Lite endpoint so no API key is required. Every failure
mode (no network, blocked request, layout change) degrades to an empty list;
the caller simply shows nothing.
"""

import html
import json
import re
import threading
import time
import urllib.parse
import urllib.request
from collections import OrderedDict

DDG_URL = "https://lite.duckduckgo.com/lite/"
WIKI_SEARCH_TR = "https://tr.wikipedia.org/w/api.php"
WIKI_SEARCH_EN = "https://en.wikipedia.org/w/api.php"
WIKIDATA_API = "https://www.wikidata.org/w/api.php"

# Research is best-effort and runs on the server's single HTTP thread, so both
# per-request sockets and the total wall-clock budget are capped tightly.
DEFAULT_TIMEOUT = 3.0
MAX_TIMEOUT = 5.0
RESEARCH_DEADLINE = 6.0
CACHE_TTL = 120.0
CACHE_SIZE = 256
_cache_lock = threading.Lock()
_cache = OrderedDict()
# Wikidata property for "capital" (P36).
_CAPITAL_RE = re.compile(
    r"\b(türkiye|turkey|fransa|france|almanya|germany|japonya|japan|"
    r"ispanya|spain|italya|italy|ingiltere|england|rusya|russia|"
    r"kanada|canada|avustralya|australia|brezilya|brazil|hindistan|india|"
    r"çin|china|mısır|egypt|yunanistan|greece)\b.{0,20}\b(başkent\w*|capital)\b",
    re.IGNORECASE,
)
_COUNTRY_ALIASES = {
    "türkiye": "Türkiye", "turkey": "Türkiye", "türkiye cumhuriyeti": "Türkiye",
    "fransa": "France", "france": "France", "almanya": "Germany", "germany": "Germany",
    "japonya": "Japan", "japan": "Japan", "ispanya": "Spain", "spain": "Spain",
    "italya": "Italy", "italy": "Italy", "ingiltere": "United Kingdom",
    "england": "United Kingdom", "rusya": "Russia", "russia": "Russia",
    "kanada": "Canada", "canada": "Canada", "avustralya": "Australia",
    "australia": "Australia", "brezilya": "Brazil", "brazil": "Brazil",
    "hindistan": "India", "india": "India", "çin": "China", "china": "China",
    "mısır": "Egypt", "egypt": "Egypt", "yunanistan": "Greece", "greece": "Greece",
}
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


def _fetch_lite(query: str, timeout: float) -> str:
    """POST the query to DuckDuckGo Lite (GET is often served a bot page)."""
    data = urllib.parse.urlencode({"q": query}).encode("utf-8")
    request = urllib.request.Request(DDG_URL, data=data, headers={
        "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                       "AppleWebKit/537.36 (KHTML, like Gecko) "
                       "Chrome/124.0 Safari/537.36"),
        "Accept-Language": "tr-TR,tr;q=0.9,en;q=0.8",
        "Content-Type": "application/x-www-form-urlencoded",
    })
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8", "replace")


def _parse_results(page: str, max_results: int) -> list:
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


def _wiki_search(base: str, lang: str, query: str, timeout: float,
                  max_results: int) -> list:
    params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "format": "json",
        "utf8": 1,
        "srlimit": max_results,
        "srprop": "snippet|timestamp",
    }
    url = base + "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(url, headers={
        "User-Agent": "birdilBot/1.0 (educational project; local inference UI)",
        "Accept": "application/json",
        "Accept-Language": "tr-TR,tr;q=0.9,en;q=0.8",
    })
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8", "replace"))
    host = "tr.wikipedia.org" if lang == "tr" else "en.wikipedia.org"
    results = []
    for item in (data.get("query") or {}).get("search") or []:
        title = _clean(item.get("title") or "")
        if not title:
            continue
        snippet = _clean(item.get("snippet") or "")
        page_title = (item.get("title") or "").replace(" ", "_")
        page_url = f"https://{host}/wiki/" + urllib.parse.quote(page_title)
        entry = {"title": title, "url": page_url, "snippet": snippet}
        if item.get("timestamp"):
            entry["published_at"] = item["timestamp"]
        results.append(entry)
    return results


def _fetch_wikidata_capital(query: str, timeout: float) -> str:
    """Answer simple '<country> başkenti / capital' lookups with P36."""
    match = _CAPITAL_RE.search(query or "")
    if not match:
        return ""
    country = ""
    for token, canonical in _COUNTRY_ALIASES.items():
        if re.search(r"\b" + re.escape(token) + r"\b", query, re.IGNORECASE):
            country = canonical
            break
    if not country:
        return ""
    site = "trwiki" if country == "Türkiye" else "enwiki"
    params = {
        "action": "wbgetentities",
        "sites": site,
        "titles": country,
        "props": "claims",
        "format": "json",
    }
    url = WIKIDATA_API + "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(url, headers={
        "User-Agent": "birdilBot/1.0 (educational project; local inference UI)",
        "Accept": "application/json",
    })
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8", "replace"))
    entities = data.get("entities") or {}
    if not entities:
        return ""
    claims = next(iter(entities.values())).get("claims") or {}
    qids = [
        c.get("mainsnak", {}).get("datavalue", {}).get("value", {}).get("id")
        for c in claims.get("P36") or []
    ]
    qids = [qid for qid in qids if qid]
    if not qids:
        return ""
    params = {
        "action": "wbgetentities",
        "ids": "|".join(qids),
        "props": "labels",
        "languages": "tr|en",
        "format": "json",
    }
    url = WIKIDATA_API + "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(url, headers={
        "User-Agent": "birdilBot/1.0 (educational project; local inference UI)",
        "Accept": "application/json",
    })
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8", "replace"))
    for entity in (data.get("entities") or {}).values():
        labels = entity.get("labels") or {}
        label = (labels.get("tr") or labels.get("en") or {}).get("value", "")
        if label:
            return label
    return ""


def _fetch_wiki_article_capital(query: str, timeout: float) -> str:
    """Fallback for capital lookups: read the country's lead sentence."""
    if not _CAPITAL_RE.search(query or ""):
        return ""
    country = ""
    for token, canonical in _COUNTRY_ALIASES.items():
        if re.search(r"\b" + re.escape(token) + r"\b", query, re.IGNORECASE):
            country = canonical
            break
    if not country:
        return ""
    lang = "tr" if country == "Türkiye" else "en"
    base = WIKI_SEARCH_TR if lang == "tr" else WIKI_SEARCH_EN
    params = {
        "action": "query",
        "prop": "extracts",
        "exintro": 1,
        "explaintext": 1,
        "titles": country,
        "format": "json",
        "redirects": 1,
    }
    url = base + "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(url, headers={
        "User-Agent": "birdilBot/1.0 (educational project; local inference UI)",
        "Accept": "application/json",
    })
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8", "replace"))
    entities = (data.get("query") or {}).get("pages") or {}
    if not entities:
        return ""
    extract = next(iter(entities.values())).get("extract") or ""
    pattern = (r"([A-ZÇĞİÖŞÜ][a-zçğıöşü]+(?:\s+[A-ZÇĞİÖŞÜ][a-zçğıöşü]+)?)"
               r",\s*Türkiye(?: Cumhuriyeti)?'nin başkenti")
    if lang == "en":
        pattern = r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+is\s+the\s+capital(?:\s+city)?\s+of\s+" + re.escape(country)
    match = re.search(pattern, extract)
    return match.group(1) if match else ""


def _fetch_wikipedia(query: str, timeout: float, max_results: int) -> list:
    queries = [(WIKI_SEARCH_TR, "tr", query), (WIKI_SEARCH_EN, "en", query)]
    # Extra variants help short lookups ("türkiye başkenti") where the
    # default full-text search mostly returns incidental phrase matches.
    low = query.lower()
    extra = []
    if "başkent" in low and "capital" not in low:
        extra.append((WIKI_SEARCH_TR, "tr", '"' + query.replace("başkenti", "başkenti") + '"'))
        extra.append((WIKI_SEARCH_EN, "en", query + " capital"))
    if "capital" in low and "başkent" not in low:
        extra.append((WIKI_SEARCH_TR, "tr", query + " başkent"))
    results = []
    for base, lang, q in queries + extra:
        try:
            results.extend(_wiki_search(base, lang, q, timeout, max_results))
        except Exception:
            continue
    # Deduplicate by URL/title while preserving order.
    seen = set()
    unique = []
    for item in results:
        key = item.get("url") or item.get("title")
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    # Rank by relevance to query so the concise answer can pick the best one.
    unique.sort(key=lambda it: _answer_score(it, query), reverse=True)
    return unique[:max_results]


def _clean_snippet(text: str) -> str:
    """Remove common search-snippet boilerplate and normalize whitespace."""
    if not text:
        return ""
    cleaned = html.unescape(text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    # Drop leading relative/date prefixes like "3 days ago — " or "12 May 2026 - "
    cleaned = re.sub(
        r"^(?:\d+\s+(?:saat|gün|hafta|ay|yıl|hour|hours|day|days|week|weeks|month|months|year|years)\s+(?:önce|ago)|\d{1,2}\s+\w+\s+\d{4})\s*[-–—·•|]\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    # Drop trailing "Read more" / "Devamını oku" boilerplate
    cleaned = re.sub(
        r"\s*(?:read more|learn more|devamını oku|daha fazla oku|see more)\.?$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    return cleaned.strip(" \t\r\n-–—·•|")


def _truncate_word_boundary(text: str, max_len: int = 180) -> str:
    """Truncate text cleanly at a word boundary."""
    if len(text) <= max_len:
        return text
    cut = text[: max_len - 1].rsplit(" ", 1)[0].rstrip(" ,;:-–—")
    if not cut:
        cut = text[: max_len - 3].rstrip()
    return cut + "..."


def _answer_score(item: dict, query: str) -> int:
    text = ((item.get("title") or "") + " " + (item.get("snippet") or "")).lower()
    q = (query or "").lower()
    words = [w for w in re.findall(r"\w+", q, flags=re.UNICODE) if len(w) > 2]
    score = sum(1 for w in words if w in text)
    # Bonus when snippet actually contains an answer-like fact.
    if item.get("snippet"):
        score += 1
    # Prefer snippets mentioning capital/başkent when asked.
    if any(w in q for w in ("başkent", "capital")) and ("başkent" in text or "capital" in text):
        score += 3
    # Prefer current/recent mentions when the query asks for up-to-date info.
    if any(w in q for w in ("güncel", "son", "bugün", "şu an", "şimdi", "latest", "current", "today", "now", "recent")):
        if any(y in text for y in ("2025", "2026", "2027", "bugün", "today", "güncel", "current")):
            score += 2
    return score


def _best_sentence(text: str, query_words: list[str]) -> str:
    """Pick the most relevant concise sentence from a snippet."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) >= 12]
    if not sentences:
        return text
    if not query_words or len(sentences) == 1:
        return sentences[0]
    best = max(
        sentences,
        key=lambda s: (sum(1 for w in query_words if w in s.lower()), -len(s)),
    )
    return best


def pick_web_answer(results: list, query: str = "") -> str:
    """Pick a short, clean, user-facing answer from web results."""
    if not results:
        return ""
    q = (query or "").strip().lower()
    q_words = [w for w in re.findall(r"\w+", q, flags=re.UNICODE) if len(w) > 2]
    # Exact structured fact (e.g. "Ankara") wins over noisy snippets.
    if len(results) == 1 and results[0].get("title") == results[0].get("snippet"):
        return _clean_snippet(results[0]["title"])
    ranked = sorted(results, key=lambda it: _answer_score(it, q), reverse=True)
    for item in ranked:
        snippet = _clean_snippet(item.get("snippet") or "")
        title = _clean_snippet(item.get("title") or "")
        text = snippet or title
        if not text:
            continue
        answer = _best_sentence(text, q_words)
        answer = _truncate_word_boundary(answer, max_len=180)
        if q and answer.lower() == q:
            continue
        # Keep genuine one-word answers (e.g. "Ankara"), skip tiny junk.
        if len(answer) < 3:
            continue
        return answer
    return ""


def cached_web_research(query: str, max_results: int = 3) -> list | None:
    """Return cached results without any network I/O, or ``None`` on miss."""
    query = (query or "").strip()
    if not query:
        return []
    return _cache_get((query.casefold(), max(1, int(max_results))))


def clear_cache() -> None:
    """Drop all cached research results (mainly for tests)."""
    with _cache_lock:
        _cache.clear()


def _cache_get(key: tuple) -> list | None:
    now = time.monotonic()
    with _cache_lock:
        entry = _cache.get(key)
        if entry is None:
            return None
        expires, value = entry
        if now >= expires:
            del _cache[key]
            return None
        _cache.move_to_end(key)
        return [dict(item) for item in value]


def _cache_set(key: tuple, value: list) -> None:
    with _cache_lock:
        _cache[key] = (time.monotonic() + CACHE_TTL,
                       [dict(item) for item in value])
        _cache.move_to_end(key)
        while len(_cache) > CACHE_SIZE:
            _cache.popitem(last=False)


def _research_uncached(query: str, max_results: int,
                       timeout: float, deadline: float) -> list:
    def remaining() -> float:
        return min(timeout, max(0.05, deadline - time.monotonic()))

    # DuckDuckGo occasionally serves a bot-challenge page on a single attempt,
    # so retry once before giving up.
    for _ in range(2):
        if time.monotonic() >= deadline:
            return []
        try:
            page = _fetch_lite(query, remaining())
        except Exception:
            continue
        results = _parse_results(page, max_results)
        if results:
            return results
    # Structured fact lookup (e.g. "türkiye başkenti" -> "Ankara") is exact
    # and avoids noisy search snippets.
    if time.monotonic() < deadline:
        try:
            capital = _fetch_wikidata_capital(query, remaining())
            if capital:
                return [{"title": capital, "url": "", "snippet": capital}]
        except Exception:
            pass
    if time.monotonic() < deadline:
        try:
            capital = _fetch_wiki_article_capital(query, remaining())
            if capital:
                return [{"title": capital, "url": "", "snippet": capital}]
        except Exception:
            pass
    # Fallback: Wikipedia search API is more stable for factual lookups.
    if time.monotonic() < deadline:
        try:
            results = _fetch_wikipedia(query, remaining(), max_results)
            if results:
                return results
        except Exception:
            pass
    return []


def _classify_source(host: str) -> str:
    """Classify a parsed lowercase hostname without substring spoofing."""
    if not host:
        return "unknown"
    host = host.rstrip(".")
    official_suffixes = (".gov", ".edu", ".gov.tr")
    reference_domains = ("wikipedia.org", "wikidata.org")
    if any(host.endswith(suffix) for suffix in official_suffixes):
        return "official_domain"
    if any(host == domain or host.endswith("." + domain)
           for domain in reference_domains):
        return "reference_domain"
    return "unknown"


def _extract_published_year(item: dict) -> int | None:
    """Return a publication year only from explicit metadata fields."""
    raw = item.get("published_at") or item.get("published_date") or item.get("date")
    if not raw:
        return None
    match = re.match(r"^\s*((?:19|20)\d{2})\b", str(raw))
    return int(match.group(1)) if match else None


def _source_score(reliability: str, date_checked: bool) -> float:
    """Compute a conservative domain/date heuristic score in [0.0, 1.0].

    Note: This does not measure factual accuracy and must not be presented
    to users as a truth or confidence percentage.
    """
    base = {
        "official_domain": 0.8,
        "reference_domain": 0.7,
    }.get(reliability, 0.3)
    return round(min(1.0, base + (0.1 if date_checked else 0.0)), 2)


def web_research(query: str, max_results: int = 3,
                 timeout: float = DEFAULT_TIMEOUT) -> list:
    """Return up to ``max_results`` dicts with title/url/snippet, or [].

    Results are cached briefly (TTL) and the whole lookup — including all
    fallback sources — is bounded by ``RESEARCH_DEADLINE`` seconds so a slow
    network never blocks other requests for long.
    """
    query = (query or "").strip()
    if not query:
        return []
    key = (query.casefold(), max(1, int(max_results)))
    cached = _cache_get(key)
    if cached is not None:
        return cached
    budget = max(0.1, min(float(timeout), MAX_TIMEOUT))
    deadline = time.monotonic() + min(budget * 2.0, RESEARCH_DEADLINE)
    results = _research_uncached(query, key[1], budget, deadline)
    for item in results:
        if not item.get("url"):
            continue
        host = (urllib.parse.urlparse(item.get("url", "")).hostname or "").lower().rstrip(".")
        reliability = _classify_source(host)
        pub_year = _extract_published_year(item)
        date_checked = pub_year is not None
        item["source_domain"] = host
        item["source_reliability"] = reliability
        item["published_year"] = pub_year
        item["date_checked"] = date_checked
        item["source_score"] = _source_score(reliability, date_checked)
    _cache_set(key, results)
    return results
