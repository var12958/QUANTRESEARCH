"""
Web research provider using Tavily for general web searches.
Used for management commentary, investor presentations, and company filings.
"""

from __future__ import annotations
import traceback
from loguru import logger

import config
from data.base_provider import BaseWebResearchProvider
from utils.cache import cached

try:
    from tavily import TavilyClient
    _TAVILY_AVAILABLE = bool(config.TAVILY_API_KEY)
except ImportError:
    _TAVILY_AVAILABLE = False

try:
    from duckduckgo_search import DDGS
    _DDG_AVAILABLE = True
except ImportError:
    _DDG_AVAILABLE = False


class TavilyWebResearchProvider(BaseWebResearchProvider):
    """Web research via Tavily — returns clean structured results."""

    def __init__(self):
        self._client = TavilyClient(api_key=config.TAVILY_API_KEY) if _TAVILY_AVAILABLE else None

    def is_available(self) -> bool:
        return _TAVILY_AVAILABLE and self._client is not None

    @cached(ttl=config.CACHE_TTL_NEWS, key_prefix="web_research_tavily")
    def search(self, query: str, max_results: int = 5) -> list[dict]:
        if not self.is_available():
            return []
        try:
            logger.info(f"Tavily web search: '{query}'")
            results = self._client.search(
                query=query,
                search_depth="advanced",
                max_results=max_results,
                include_answer=True,
            )
            output = []
            for r in results.get("results", []):
                output.append({
                    "title": r.get("title", ""),
                    "content": r.get("content", "")[:800],
                    "url": r.get("url", ""),
                    "source": r.get("source", ""),
                    "published_date": r.get("published_date", ""),
                    "score": r.get("score", 0),
                })
            return output
        except Exception as e:
            logger.error(f"Tavily web research error: {e}")
            return []

    def get_answer(self, query: str) -> str:
        """Use Tavily's answer synthesis for a direct question."""
        if not self.is_available():
            return ""
        try:
            result = self._client.search(
                query=query,
                search_depth="advanced",
                max_results=5,
                include_answer=True,
            )
            return result.get("answer", "") or ""
        except Exception as e:
            logger.error(f"Tavily answer error: {e}")
            return ""


class DuckDuckGoWebResearchProvider(BaseWebResearchProvider):
    """Fallback web research using DuckDuckGo."""

    def is_available(self) -> bool:
        return _DDG_AVAILABLE

    @cached(ttl=config.CACHE_TTL_NEWS, key_prefix="web_research_ddg")
    def search(self, query: str, max_results: int = 5) -> list[dict]:
        if not _DDG_AVAILABLE:
            return []
        try:
            logger.info(f"DuckDuckGo web search: '{query}'")
            ddgs = DDGS()
            results = list(ddgs.text(query, max_results=max_results))
            return [
                {
                    "title": r.get("title", ""),
                    "content": r.get("body", "")[:800],
                    "url": r.get("href", ""),
                    "source": r.get("href", ""),
                    "published_date": "",
                    "score": 0,
                }
                for r in results
            ]
        except Exception as e:
            logger.error(f"DuckDuckGo web research error: {e}")
            return []


class CompositeWebResearchProvider(BaseWebResearchProvider):
    """Combines Tavily (primary) with DuckDuckGo (fallback)."""

    def __init__(self):
        self._tavily = TavilyWebResearchProvider()
        self._ddg = DuckDuckGoWebResearchProvider()

    def is_available(self) -> bool:
        return self._tavily.is_available() or self._ddg.is_available()

    def search(self, query: str, max_results: int = 5) -> list[dict]:
        if self._tavily.is_available():
            results = self._tavily.search(query, max_results)
            if results:
                return results
        if self._ddg.is_available():
            return self._ddg.search(query, max_results)
        return []

    def get_answer(self, query: str) -> str:
        if self._tavily.is_available():
            return self._tavily.get_answer(query)
        return ""
