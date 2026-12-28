"""
News & Sentiment Agent.
Fetches and analyzes recent news for the company.
"""
from __future__ import annotations
from datetime import datetime
from agents.base_agent import BaseAgent
from data.base_provider import CompanyInfo
from services.news_service import NewsService
from utils.prompts import NEWS_SENTIMENT_PROMPT
from utils.source_tracker import SourceTracker, Evidence
import config
from loguru import logger


class NewsAgent(BaseAgent):
    AGENT_NAME = "news"

    def __init__(self):
        super().__init__()
        self._news_service = NewsService()

    def run(self, company: CompanyInfo, tracker: SourceTracker) -> dict:
        logger.info(f"[NewsAgent] Analyzing news for {company.nse_ticker}")

        articles = self._news_service.get_company_news(
            company.nse_ticker, company.company_name, days=config.NEWS_PRIORITY_DAYS
        )

        if not articles:
            logger.warning(f"[NewsAgent] No news found for {company.nse_ticker}")
            return {
                "score": 5.0,
                "status": "completed",
                "score_reasoning": "No recent news found. Score set to neutral.",
                "overall_sentiment": "Neutral",
                "news_items": [],
                "key_developments": "No recent news articles were found for this company.",
                "latest_news_date": "N/A",
            }

        news_text = self._news_service.format_news_for_llm(articles)
        current_date = datetime.now().strftime("%Y-%m-%d")

        prompt = NEWS_SENTIMENT_PROMPT.format(
            company_name=company.company_name,
            nse_ticker=company.nse_ticker,
            current_date=current_date,
            news_articles=news_text,
        )

        result = self._call_llm(prompt)

        if result is None:
            result = {
                "score": 5.0,
                "status": "completed_rule_based",
                "score_reasoning": "LLM unavailable. News retrieved but not analyzed.",
                "overall_sentiment": "Neutral",
                "news_items": [a.to_dict() for a in articles[:5]],
                "key_developments": f"{len(articles)} news articles found. Analysis unavailable.",
                "latest_news_date": articles[0].published_date if articles else "N/A",
            }
        else:
            result["status"] = "completed"

        # Add evidence
        for a in articles[:3]:
            tracker.add_evidence(Evidence(
                claim=f"News: {a.headline[:80]}",
                value=a.sentiment or "Unclassified",
                source_name=a.source,
                source_url=a.url,
                publication_date=a.published_date,
                evidence_text=a.summary[:300],
                confidence=0.80,
                agent_name=self.AGENT_NAME,
                document_type="news",
            ))

        logger.info(f"[NewsAgent] Score: {result.get('score', 'N/A')}, Articles: {len(articles)}")
        return result
