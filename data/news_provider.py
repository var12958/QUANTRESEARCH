"""
News provider using Tavily (primary) with DuckDuckGo fallback.
Tavily is AI-optimized for agent use; DuckDuckGo is free with no key.
"""

from __future__ import annotations
import traceback
from datetime import datetime, timedelta
from typing import Optional

from loguru import logger

import config
from data.base_provider import BaseNewsProvider, NewsArticle
from utils.cache import cached

# Tavily
try:
    from tavily import TavilyClient
    _TAVILY_AVAILABLE = bool(config.TAVILY_API_KEY)
except ImportError:
    _TAVILY_AVAILABLE = False
    logger.warning("tavily-python not installed.")

# DuckDuckGo fallback
try:
    from duckduckgo_search import DDGS
    _DDG_AVAILABLE = True
except ImportError:
    _DDG_AVAILABLE = False


class TavilyNewsProvider(BaseNewsProvider):
    """
    Fetches news using Tavily Search API.
    Best for agent-use: returns clean, AI-optimized search results.
    """

    def __init__(self):
        self._client = TavilyClient(api_key=config.TAVILY_API_KEY) if _TAVILY_AVAILABLE else None

    def is_available(self) -> bool:
        return _TAVILY_AVAILABLE and self._client is not None

    @cached(ttl=config.CACHE_TTL_NEWS, key_prefix="news_tavily")
    def search_news(self, query: str, days: int = config.NEWS_PRIORITY_DAYS) -> list[NewsArticle]:
        if not self.is_available():
            return []
        try:
            logger.info(f"Tavily news search: '{query}' (last {days} days)")
            results = self._client.search(
                query=query,
                search_depth="advanced",
                max_results=config.NEWS_MAX_ARTICLES,
                include_answer=False,
                include_raw_content=False,
                days=max(days, 7),  # Tavily min is a few days
            )
            articles = []
            for r in results.get("results", []):
                articles.append(NewsArticle(
                    headline=r.get("title", ""),
                    summary=r.get("content", "")[:500],
                    url=r.get("url", ""),
                    source=r.get("source", ""),
                    published_date=r.get("published_date", ""),
                ))
            return articles
        except Exception as e:
            logger.error(f"Tavily news error: {e}")
            return []


class DuckDuckGoNewsProvider(BaseNewsProvider):
    """
    Free fallback news provider using DuckDuckGo Search.
    No API key required. Rate-limited.
    """

    def is_available(self) -> bool:
        return _DDG_AVAILABLE

    @cached(ttl=config.CACHE_TTL_NEWS, key_prefix="news_ddg")
    def search_news(self, query: str, days: int = config.NEWS_PRIORITY_DAYS) -> list[NewsArticle]:
        if not _DDG_AVAILABLE:
            return []
        try:
            logger.info(f"DuckDuckGo news search: '{query}'")
            ddgs = DDGS()
            results = list(ddgs.news(
                keywords=query,
                max_results=config.NEWS_MAX_ARTICLES,
                timelimit="d" if days <= 1 else "w",
            ))
            articles = []
            for r in results:
                articles.append(NewsArticle(
                    headline=r.get("title", ""),
                    summary=r.get("body", "")[:500],
                    url=r.get("url", ""),
                    source=r.get("source", ""),
                    published_date=r.get("date", ""),
                ))
            return articles
        except Exception as e:
            logger.error(f"DuckDuckGo news error: {e}")
            return []


class CompositeNewsProvider(BaseNewsProvider):
    """
    Tries Tavily first; falls back to DuckDuckGo.
    Deduplicates results by URL.
    """

    def __init__(self):
        self._tavily = TavilyNewsProvider()
        self._ddg = DuckDuckGoNewsProvider()

    def is_available(self) -> bool:
        return self._tavily.is_available() or self._ddg.is_available()

    def search_news(self, query: str, days: int = config.NEWS_PRIORITY_DAYS) -> list[NewsArticle]:
        articles = []

        if self._tavily.is_available():
            articles = self._tavily.search_news(query, days)
            logger.debug(f"Tavily returned {len(articles)} articles for '{query}'")

        if not articles and self._ddg.is_available():
            logger.info("Falling back to DuckDuckGo for news")
            articles = self._ddg.search_news(query, days)

        # Deduplicate by URL
        seen_urls: set[str] = set()
        unique = []
        for a in articles:
            if a.url not in seen_urls:
                seen_urls.add(a.url)
                unique.append(a)

        return unique
