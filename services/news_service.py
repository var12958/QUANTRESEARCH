"""
News service — searches and formats news for agents.
"""
from __future__ import annotations
from datetime import datetime
from loguru import logger

import config
from data.news_provider import CompositeNewsProvider
from data.base_provider import NewsArticle


class NewsService:
    def __init__(self):
        self._provider = CompositeNewsProvider()

    def get_company_news(self, ticker: str, company_name: str, days: int = config.NEWS_PRIORITY_DAYS) -> list[NewsArticle]:
        """Fetch news for a company using multiple targeted queries."""
        queries = [
            f"{company_name} NSE stock news",
            f"{ticker} NSE latest news results",
            f"{company_name} quarterly results announcement",
        ]
        all_articles: list[NewsArticle] = []
        seen_urls: set[str] = set()

        for query in queries[:config.NEWS_SEARCH_QUERIES_MAX]:
            articles = self._provider.search_news(query, days=days)
            for a in articles:
                if a.url not in seen_urls:
                    seen_urls.add(a.url)
                    all_articles.append(a)

        logger.info(f"NewsService: {len(all_articles)} unique articles for {ticker}")
        return all_articles[:config.NEWS_MAX_ARTICLES]

    def format_news_for_llm(self, articles: list[NewsArticle]) -> str:
        """Format news articles as readable text for LLM prompts."""
        if not articles:
            return "No recent news articles found."
        lines = [f"Total articles: {len(articles)}\n"]
        for i, a in enumerate(articles, 1):
            lines.append(f"[{i}] {a.headline}")
            lines.append(f"    Source: {a.source} | Date: {a.published_date or 'Unknown'}")
            lines.append(f"    Summary: {a.summary[:300]}")
            lines.append(f"    URL: {a.url}")
            lines.append("")
        return "\n".join(lines)
