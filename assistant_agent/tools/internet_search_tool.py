"""Discover public links through Tavily keyless or DDGS."""

import json
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from threading import BoundedSemaphore
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from ddgs import DDGS
from ddgs.exceptions import DDGSException


MAX_RESULTS = 4
TAVILY_SEARCH_URL = "https://api.tavily.com/search"


class SearchUnavailable(RuntimeError):
    """The search provider failed or could not finish within the time limit."""


class SearchRateLimited(SearchUnavailable):
    """The provider refused the lookup because the usage limit was reached."""


class SearchTool:
    """Return ranked links without blocking the graph past its lookup timeout."""

    def __init__(self, provider: str = "tavily"):
        """Reserve two worker slots for provider calls that may outlive their wait."""
        if provider not in ("tavily", "ddgs"):
            raise ValueError("SIGNAL_SEARCH_PROVIDER must be tavily or ddgs.")
        self.provider = provider
        self._workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="signal-search")
        self._slots = BoundedSemaphore(2)

    def _lookup(self, query: str, timeout: float) -> list[dict]:
        """Run only the selected provider so discovery failures remain observable."""
        if self.provider == "ddgs":
            try:
                with DDGS(timeout=min(5, timeout)) as ddgs:
                    return ddgs.text(query, max_results=MAX_RESULTS)
            except DDGSException as error:
                if str(error) == "No results found.":
                    return []
                raise SearchUnavailable("DDGS lookup failed") from error
        return self._tavily(query, timeout)

    @staticmethod
    def _tavily(query: str, timeout: float) -> list[dict]:
        """Request search links from Tavily's public, rate-limited keyless API."""
        payload = {"query": query, "search_depth": "basic", "max_results": MAX_RESULTS}
        request = Request(
            TAVILY_SEARCH_URL, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "X-Tavily-Access-Mode": "keyless"},
        )
        try:
            with urlopen(request, timeout=timeout) as response:
                data = json.loads(response.read(512_000))
        except HTTPError as error:
            error.close()
            if error.code in (429, 432):
                raise SearchRateLimited("Tavily keyless search limit reached") from error
            raise SearchUnavailable(f"Tavily search returned HTTP {error.code}") from error
        except ValueError as error:
            raise SearchUnavailable("Tavily returned invalid JSON") from error
        results = data.get("results") if isinstance(data, dict) else None
        if not isinstance(results, list):
            raise SearchUnavailable("Tavily returned an invalid results list")
        return [{"href": item["url"]} for item in results[:MAX_RESULTS]
                if isinstance(item, dict) and isinstance(item.get("url"), str) and item["url"]]

    def search(self, query: str, timeout: float) -> list[dict]:
        """Allow at most two outstanding lookups, even if timed-out work is still running."""
        if timeout <= 0 or not self._slots.acquire(blocking=False):
            raise SearchUnavailable("Search capacity or time budget exhausted")
        try:
            future = self._workers.submit(self._lookup, query, timeout)
        except RuntimeError as error:
            self._slots.release()
            raise SearchUnavailable("Search is shutting down") from error
        future.add_done_callback(lambda _: self._slots.release())
        try:
            return future.result(timeout=timeout)
        except FutureTimeout as error:
            future.cancel()
            raise SearchUnavailable("Search timed out") from error
        except (OSError, DDGSException) as error:
            raise SearchUnavailable("Search provider unavailable") from error

    def close(self) -> None:
        """Stop accepting lookups and cancel any work that has not started."""
        self._workers.shutdown(wait=False, cancel_futures=True)
