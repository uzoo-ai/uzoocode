"""web_search tool — pluggable search providers with a parallel public aggregate.

Auto-selection picks a credentialed backend (Tavily, then Brave) when its API
key resolves, else the ``public`` aggregate. The aggregate fans out to several
key-free HTML scrapers in parallel — DuckDuckGo, Mojeek, Ecosia — and merges
results by URL, so a single engine's bot-wall never takes the tool down
(mirrors oh-my-pi's ``PublicWebProvider`` shape).

Scraping engines go through ``curl_cffi`` with a Chrome TLS impersonation that
passes bot-detection far better than plain ``httpx`` from datacenter/shared
egress IPs. Credentialed JSON APIs (Tavily, Brave) keep using ``httpx``.
"""

from __future__ import annotations

import html.parser
import os
import time
import urllib.parse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx
from curl_cffi import requests as crequests

from uzoocode.tools.base import Tool, ToolResult


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str


class WebSearchProvider(Protocol):
    name: str

    def search(self, query: str, count: int) -> list[SearchResult]:
        ...


# --- Shared helpers -------------------------------------------------------------

_NONE_CONF_MSG = "{key} not configured (set {key} in config.yml search section or the {env} env var)"

_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0"
)

_SCRAPE_HEADERS = {
    "User-Agent": _USER_AGENT,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


def _unescape(text: str) -> str:
    import html as _htmllib

    return _htmllib.unescape(text)


def _strip_tags(text: str) -> str:
    """Strip residual HTML tags then unescape entities."""
    out: list[str] = []
    in_tag = False
    for ch in text:
        if ch == "<":
            in_tag = True
        elif ch == ">":
            in_tag = False
        elif not in_tag:
            out.append(ch)
    return _unescape("".join(out))


def _clean(url: str) -> str:
    """Unescape, unpack DDG redirects, and normalize to an absolute https URL."""
    url = _unescape(url).strip()
    if url.startswith("//"):
        url = "https:" + url
    m = url.find("/l/?uddg=")
    if m != -1:
        url = urllib.parse.unquote(url[m + len("/l/?uddg="):].split("&", 1)[0])
    return url


# --- DuckDuckGo (public, no key) ---------------------------------------------

class _ResultHTMLParser(html.parser.HTMLParser):
    """Extract paired result__a (title+href) / result__snippet rows (DDG html)."""

    def __init__(self) -> None:
        super().__init__()
        self._rows: list[SearchResult] = []
        self._cur: dict[str, str | None] = {"title": None, "url": None}
        self._in_a = False
        self._capture_a = False
        self._in_snippet = False
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        attrs = dict(attrs)
        if tag == "a" and "result__a" in attrs.get("class", "").split():
            self._in_a = True
            self._capture_a = True
            self._buf = []
            self._cur = {"title": None, "url": attrs.get("href")}
        elif tag == "a" and "result__snippet" in attrs.get("class", "").split():
            self._in_snippet = True
            self._buf = []

    def handle_data(self, data: str) -> None:
        if self._capture_a or self._in_snippet:
            self._buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_a:
            self._cur["title"] = _unescape("".join(self._buf)).strip()
            self._in_a = False
            self._capture_a = False
            if self._cur.get("url") and self._cur["title"]:
                self._rows.append(
                    SearchResult(title=self._cur["title"], url=self._cur["url"], snippet="")
                )
            self._cur = {"title": None, "url": None}
        elif tag == "a" and self._in_snippet:
            snippet = _unescape("".join(self._buf)).strip()
            self._in_snippet = False
            if self._rows:
                self._rows[-1] = SearchResult(
                    title=self._rows[-1].title,
                    url=self._rows[-1].url,
                    snippet=snippet,
                )

    def rows(self) -> list[SearchResult]:
        return self._rows


class _DDGHTMLParser:
    """First ``count`` result rows from the ``html.duckduckgo.com`` response."""

    def parse(self, body: str, count: int) -> list[SearchResult]:
        parser = _ResultHTMLParser()
        parser.feed(body)
        rows = [r for r in parser.rows() if r.title and r.url]
        for r in rows:
            r.snippet = _strip_tags(r.snippet)
            r.url = _clean(r.url)
        return rows[:count]


class _DDGLiteParser:
    """First ``count`` results from the ``lite.duckduckgo.com`` response.

    Rows are paired in document order: ``result-link`` anchor (href+title)
    followed by its ``result-snippet`` block.
    """

    def parse(self, body: str, count: int) -> list[SearchResult]:
        links: list[SearchResult] = []
        snippets: list[str] = []
        parser = _LiteRowParser(links, snippets)
        parser.feed(body)
        out: list[SearchResult] = []
        for i, ln in enumerate(links[:count]):
            snippet = snippets[i] if i < len(snippets) else ""
            out.append(SearchResult(title=ln.title, url=_clean(ln.url), snippet=_strip_tags(snippet)))
        return out


class _LiteRowParser(html.parser.HTMLParser):
    """Collect DDG lite ``result-link`` anchors and ``result-snippet`` cells."""

    def __init__(self, links: list[SearchResult], snippets: list[str]) -> None:
        super().__init__()
        self.links = links
        self.snippets = snippets
        self._in_link = False
        self._href: str | None = None
        self._buf: list[str] = []
        self._in_snippet = False
        self._snippet_buf: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        attrs = dict(attrs)
        if tag == "a" and "result-link" in attrs.get("class", "").split():
            self._in_link = True
            self._href = attrs.get("href")
            self._buf = []
        elif tag in ("td", "span") and "result-snippet" in attrs.get("class", "").split():
            self._in_snippet = True
            self._snippet_buf = []

    def handle_data(self, data: str) -> None:
        if self._in_link:
            self._buf.append(data)
        if self._in_snippet:
            self._snippet_buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_link:
            title = _unescape("".join(self._buf)).strip()
            self.links.append(SearchResult(title=title, url=self._href or "", snippet=""))
            self._in_link = False
            self._href = None
        elif tag in ("td", "span") and self._in_snippet:
            self.snippets.append("".join(self._snippet_buf))
            self._in_snippet = False


class DuckDuckGoProvider:
    """Public DuckDuckGo scraper. No API key required.

    Fetches the HTML frontend (then the lite frontend as fallback) through
    ``curl_cffi`` with Chrome TLS impersonation. Bot-walled → raises with a
    "configure a key" message surfaced as an error result.
    """

    name = "duckduckgo"
    _HTML_URL = "https://duckduckgo.com/html/"
    _LITE_URL = "https://lite.duckduckgo.com/lite/"
    _ANOMALY_MARKERS = (
        "anomaly",
        "captcha",
        "unusual traffic",
        "challenge-platform",
        "are you a human",
        "anomaly-modal",
    )

    def search(self, query: str, count: int) -> list[SearchResult]:
        html = self._fetch(self._HTML_URL, {"q": query})
        results = _DDGHTMLParser().parse(html, count)
        if results:
            return results
        if self._is_anomaly(html):
            lite = self._fetch(self._LITE_URL, {"q": query})
            results = _DDGLiteParser().parse(lite, count)
            if results:
                return results
            raise RuntimeError(self._wall_msg())
        if "result__a" not in html:
            raise RuntimeError(self._wall_msg())
        # Page fetched but no result__a rows and no anomaly marker.
        lite = self._fetch(self._LITE_URL, {"q": query})
        return _DDGLiteParser().parse(lite, count)

    def _fetch(self, url: str, params: dict) -> str:
        resp = crequests.get(
            url,
            params=params,
            headers=_SCRAPE_HEADERS,
            impersonate="chrome",
            timeout=15.0,
        )
        resp.raise_for_status()
        return resp.text

    def _is_anomaly(self, body: str) -> bool:
        low = body.lower()
        return any(m in low for m in self._ANOMALY_MARKERS)

    def _wall_msg(self) -> str:
        return (
            "DuckDuckGo blocked this request (bot-wall). "
            f"{_NONE_CONF_MSG.format(key='tavily_api_key', env='TAVILY_API_KEY')} "
            "or Brave to search."
        )


# --- Mojeek (public, no key, best-effort) --------------------------------------

class _MojeekParser(html.parser.HTMLParser):
    """First ``count`` results from Mojeek's ``ul.results-standard`` list."""

    def __init__(self, rows: list[SearchResult], count: int) -> None:
        super().__init__()
        self.rows = rows
        self.max = count
        self._depth = 0
        self._in_h2 = False
        self._href: str | None = None
        self._title: list[str] = []
        self._snippet: list[str] = []
        self._in_s = False
        self._cur_result: SearchResult | None = None
        self._cur_snippet: list[str] = []
        self._in_cur_s = False

    def handle_starttag(self, tag: str, attrs) -> None:
        attrs = dict(attrs)
        if tag == "h2":
            self._in_h2 = True
            self._title = []
            self._cur_snippet = []
        elif tag == "a" and self._in_h2:
            self._href = attrs.get("href")
        elif tag == "p" and "s" in attrs.get("class", "").split():
            self._in_cur_s = True
            self._cur_snippet = []

    def handle_data(self, data: str) -> None:
        if self._in_h2:
            self._title.append(data)
        if self._in_cur_s:
            self._cur_snippet.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "h2" and self._in_h2:
            title = _unescape("".join(self._title)).strip()
            if self._href and title and len(self.rows) < self.max:
                self.rows.append(
                    SearchResult(
                        title=title,
                        url=self._clean(self._href or ""),
                        snippet=_strip_tags("".join(self._cur_snippet)).strip(),
                    )
                )
            self._in_h2 = False
            self._href = None
        elif tag == "p" and self._in_cur_s:
            self._in_cur_s = False

    def _clean(self, url: str) -> str:
        return _clean(url)


class MojeekProvider:
    """Independent-index Mojeek scraper. Best-effort: datacenter IPs may be
    captcha'd; the aggregate tolerates that by treating it as no results."""

    name = "mojeek"
    _URL = "https://www.mojeek.com/search"

    def search(self, query: str, count: int) -> list[SearchResult]:
        resp = crequests.get(
            self._URL,
            params={"q": query},
            headers=_SCRAPE_HEADERS,
            impersonate="chrome",
            timeout=12.0,
        )
        resp.raise_for_status()
        body = resp.text
        if "captcha" in body.lower():
            return []
        rows: list[SearchResult] = []
        _MojeekParser(rows, count).feed(body)
        return rows


# --- Ecosia (public, no key, best-effort) --------------------------------------

class _EcosiaParser(html.parser.HTMLParser):
    """First ``count`` results from Ecosia's ``result`` blocks."""

    def __init__(self, rows: list[SearchResult], count: int) -> None:
        super().__init__()
        self.rows = rows
        self.max = count
        self._in_block = 0
        self._in_title = False
        self._href: str | None = None
        self._title_buf: list[str] = []
        self._snippet_buf: list[str] = []
        self._in_snippet = False
        self._snippet_attrs: dict = {}

    def handle_starttag(self, tag: str, attrs) -> None:
        attrs = dict(attrs)
        classes = attrs.get("class", "").split()
        if tag in ("div", "article") and "result" in classes:
            self._in_block += 1
            self._href = None
            self._title_buf = []
            self._snippet_buf = []
        elif tag == "a" and self._in_block and (
            "result-link" in classes or "result__link" in classes
        ):
            self._in_title = True
            self._href = attrs.get("href")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._title_buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_title:
            title = _unescape("".join(self._title_buf)).strip()
            if self._href and title and len(self.rows) < self.max:
                url = _clean(self._href)
                self.rows.append(SearchResult(title=title, url=url, snippet=""))
            self._in_title = False
            self._href = None


class EcosiaProvider:
    """Ecosia scraper. Best-effort: Cloudflare-walled from datacenter IPs;
    the aggregate tolerates that as no results."""

    name = "ecosia"
    _URL = "https://www.ecosia.org/search"

    def search(self, query: str, count: int) -> list[SearchResult]:
        resp = crequests.get(
            self._URL,
            params={"q": query},
            headers=_SCRAPE_HEADERS,
            impersonate="chrome",
            timeout=12.0,
        )
        if resp.status_code == 403:
            return []
        resp.raise_for_status()
        rows: list[SearchResult] = []
        _EcosiaParser(rows, count).feed(resp.text)
        return rows


# --- Tavily -------------------------------------------------------------------

class TavilyProvider:
    name = "tavily"
    _SEARCH_URL = "https://api.tavily.com/search"

    def __init__(self, api_key: str) -> None:
        self.api_key = api_key

    def search(self, query: str, count: int) -> list[SearchResult]:
        if not self.api_key:
            raise RuntimeError(_NONE_CONF_MSG.format(key=_TAVILY_KEY, env=_TAVILY_ENV))
        resp = httpx.post(
            self._SEARCH_URL,
            json={"api_key": self.api_key, "query": query, "max_results": count},
            timeout=30.0,
        )
        resp.raise_for_status()
        data = resp.json()
        results = []
        for item in data.get("results", []):
            title = item.get("title", "")
            url = item.get("url", "")
            if not title or not url:
                continue
            results.append(
                SearchResult(title=title, url=url, snippet=item.get("content", ""))
            )
        return results


# --- Brave ---------------------------------------------------------------------

class BraveProvider:
    name = "brave"
    _SEARCH_URL = "https://api.search.brave.com/res/v1/web/search"

    def __init__(self, api_key: str) -> None:
        self.api_key = api_key

    def search(self, query: str, count: int) -> list[SearchResult]:
        if not self.api_key:
            raise RuntimeError(_NONE_CONF_MSG.format(key=_BRAVE_KEY, env=_BRAVE_ENV))
        resp = httpx.get(
            self._SEARCH_URL,
            params={"q": query, "count": count},
            headers={"X-Subscription-Token": self.api_key},
            timeout=30.0,
        )
        resp.raise_for_status()
        data = resp.json()
        results = []
        for item in data.get("web", {}).get("results", []):
            title = item.get("title", "")
            url = item.get("url", "")
            if not title or not url:
                continue
            results.append(
                SearchResult(title=title, url=url, snippet=item.get("description", ""))
            )
        return results


# --- Public aggregate (parallel fan-out, like omp) ------------------------------

_ENGINE_IDS = ("duckduckgo", "mojeek", "ecosia")
_SOFT_DEADLINE_S = 5.0
_HARD_DEADLINE_S = 30.0


@dataclass
class _AggRec:
    result: SearchResult
    engines: int = 1
    best_rank: int = 0
    order: int = 0


def _dedup_key(raw_url: str) -> str:
    """Canonical URL key for merging across engines."""
    try:
        parsed = urllib.parse.urlsplit(raw_url)
    except ValueError:
        return raw_url
    host = parsed.hostname or ""
    if host.startswith("www."):
        host = host[4:]
    path = parsed.path.rstrip("/")
    return f"{host}{path}?{parsed.query}"


def _consume(futures: set, merged: dict[str, _AggRec], failures: list[str], order: dict) -> None:
    for f in futures:
        try:
            results = f.result()
        except Exception as exc:
            failures.append(str(exc))
            continue
        eng_idx = order[id(f)]
        for rank, r in enumerate(results):
            key = _dedup_key(r.url)
            if key in merged:
                rec = merged[key]
                rec.engines += 1
                if rank < rec.best_rank:
                    rec.best_rank = rank
                    rec.result = r
                rec.order = min(rec.order, eng_idx)
            else:
                merged[key] = _AggRec(result=r, engines=1, best_rank=rank, order=eng_idx)


def search_public_aggregate(
    query: str,
    count: int,
    soft_deadline: float = _SOFT_DEADLINE_S,
    hard_deadline: float = _HARD_DEADLINE_S,
) -> list[SearchResult]:
    """Fan out to every key-free engine in parallel, merge by URL, rank by
    consensus. Returns early once soft deadline passes with ≥1 engine answered."""
    merged: dict[str, _AggRec] = {}
    failures: list[str] = []
    engines = {  # order = tiebreak for merged ranking
        "duckduckgo": DuckDuckGoProvider(),
        "mojeek": MojeekProvider(),
        "ecosia": EcosiaProvider(),
    }
    order: dict[int, int] = {}
    order_ctr = 0
    with ThreadPoolExecutor(max_workers=len(engines)) as ex:
        futures = set()
        for name, eng in engines.items():
            f = ex.submit(eng.search, query, count)
            order[id(f)] = order_ctr
            order_ctr += 1
            futures.add(f)
        start = time.monotonic()
        while futures:
            remaining = hard_deadline - (time.monotonic() - start)
            if remaining <= 0:
                break
            done, futures = wait(futures, timeout=remaining, return_when=FIRST_COMPLETED)
            _consume(done, merged, failures, order)
            # Soft deadline passed with at least one engine answered → return early.
            if time.monotonic() - start > soft_deadline and merged:
                break
    results = sorted(
        merged.values(), key=lambda rec: (-rec.engines, rec.best_rank, rec.order)
    )
    return [rec.result for rec in results[:count]]


class PublicWebProvider:
    """Aggregate over every key-free engine (parallel, tolerant)."""

    name = "public"

    def search(self, query: str, count: int) -> list[SearchResult]:
        return search_public_aggregate(query, count)


# --- Registry + factory --------------------------------------------------------

PROVIDERS: dict[str, type[WebSearchProvider]] = {
    "duckduckgo": DuckDuckGoProvider,
    "mojeek": MojeekProvider,
    "ecosia": EcosiaProvider,
    "public": PublicWebProvider,
    "tavily": TavilyProvider,
    "brave": BraveProvider,
}

_TAVILY_KEY = "tavily_api_key"
_BRAVE_KEY = "brave_api_key"
_TAVILY_ENV = "TAVILY_API_KEY"
_BRAVE_ENV = "BRAVE_API_KEY"


def _resolve_key(src: dict, cfg_key: str, env_key: str) -> str | None:
    """Config wins over env fallback, mirroring omp's ``getEnvApiKey``."""
    return src.get(cfg_key) or os.environ.get(env_key)


def _new_provider(search: dict) -> WebSearchProvider:
    backend = search.get("backend")
    if backend not in PROVIDERS:
        raise ValueError(
            f"unknown search backend {backend!r} (expected one of {list(PROVIDERS)})"
        )
    cls = PROVIDERS[backend]
    if backend == "tavily":
        return cls(_resolve_key(search, _TAVILY_KEY, _TAVILY_ENV) or "")
    if backend == "brave":
        return cls(_resolve_key(search, _BRAVE_KEY, _BRAVE_ENV) or "")
    return cls()


def build_search_provider(search: dict) -> WebSearchProvider | None:
    """Instantiate a provider from config. Empty dict selects automatically:
    Tavily if its key resolves, else Brave, else the parallel public aggregate.
    Returns ``None`` when ``search.enabled`` is False (web_search disabled)."""
    search = search or {}
    if not search.get("enabled", True):
        return None
    if search.get("backend"):
        return _new_provider(search)
    if _resolve_key(search, _TAVILY_KEY, _TAVILY_ENV):
        return TavilyProvider(_resolve_key(search, _TAVILY_KEY, _TAVILY_ENV))
    if _resolve_key(search, _BRAVE_KEY, _BRAVE_ENV):
        return BraveProvider(_resolve_key(search, _BRAVE_KEY, _BRAVE_ENV))
    return PublicWebProvider()


# --- Tool ----------------------------------------------------------------------

class WebSearchTool(Tool):
    name = "web_search"
    description = (
        "Search the internet and return ranked results (title, URL, snippet). "
        "Use for current, factual, or unknown information not available locally."
    )
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query"},
            "count": {
                "type": "integer",
                "description": "Max results (1-10)",
                "default": 5,
            },
        },
        "required": ["query"],
    }

    def __init__(self, provider: WebSearchProvider) -> None:
        self._provider = provider

    def execute(self, args: dict[str, Any]) -> ToolResult:
        query = str(args.get("query", ""))
        count = args.get("count", 5)
        try:
            count = int(count)
        except (TypeError, ValueError):
            count = 5
        count = max(1, min(10, count))
        try:
            results = self._provider.search(query, count)
        except Exception as exc:
            if "not configured" in str(exc):
                return ToolResult(f"web_search: {exc}", is_error=True)
            return ToolResult(f"web_search failed: {exc}", is_error=True)
        if not results:
            return ToolResult(f"no results for {query!r}")
        blocks = []
        for i, r in enumerate(results, start=1):
            blocks.append(f"{i}. {r.title}\n   {r.url}\n   {r.snippet}")
        return ToolResult("\n\n".join(blocks))
