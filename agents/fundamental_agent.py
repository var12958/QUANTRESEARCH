"""
Fundamental Analysis Agent.
Analyzes revenue, profit, margins, ROE, ROCE, EPS growth.
Produces a Fundamental Strength Score (0–10).
"""

from __future__ import annotations
from loguru import logger

from agents.base_agent import BaseAgent
from data.base_provider import CompanyInfo, FinancialData
from services.financial_service import FinancialService
from utils.prompts import FUNDAMENTAL_ANALYSIS_PROMPT
from utils.source_tracker import Evidence, SourceTracker


class FundamentalAgent(BaseAgent):
    """Analyzes the fundamental strength of a company."""

    AGENT_NAME = "fundamental"

    def __init__(self):
        super().__init__()
        self._financial_service = FinancialService()

    def run(self, company: CompanyInfo, tracker: SourceTracker) -> dict:
        """
        Run fundamental analysis.

        Returns
        -------
        dict with keys: score, score_reasoning, strengths, concerns, key_metrics, evidence_summary
        """
        logger.info(f"[FundamentalAgent] Analyzing {company.nse_ticker}")

        # Fetch financial data
        annual_data = self._financial_service.get_annual_financials(company.nse_ticker)

        if annual_data.error and not any([annual_data.revenue, annual_data.net_profit]):
            logger.warning(f"[FundamentalAgent] No financial data for {company.nse_ticker}")
            result = self._error_result(f"Financial data unavailable: {annual_data.error}")
            result["status"] = "failed"
            return result

        # Format data for LLM
        financial_text = self._financial_service.format_financial_for_llm(annual_data)

        # Also compute growth rates for the prompt
        rev_growth = self._financial_service.compute_growth_rate(annual_data.revenue)
        profit_growth = self._financial_service.compute_growth_rate(annual_data.net_profit)

        prompt = FUNDAMENTAL_ANALYSIS_PROMPT.format(
            company_name=company.company_name,
            nse_ticker=company.nse_ticker,
            sector=company.sector or "Unknown",
            financial_data=financial_text,
        )

        result = self._call_llm(prompt)

        if result is None:
            # Return rule-based fallback
            result = self._rule_based_fallback(annual_data, rev_growth, profit_growth)
        else:
            result["status"] = "completed"

        # Add evidence to tracker
        if annual_data.revenue:
            tracker.add_evidence(Evidence(
                claim="Revenue data analyzed",
                value=str(annual_data.revenue[-1].get("value", "N/A")) if annual_data.revenue else "N/A",
                source_name="yfinance / Screener.in",
                source_url="https://finance.yahoo.com",
                publication_date="Latest available",
                evidence_text=financial_text[:500],
                confidence=0.85,
                agent_name=self.AGENT_NAME,
                document_type="api_response",
            ))

        logger.info(f"[FundamentalAgent] Score: {result.get('score', 'N/A')}")
        return result

    def _rule_based_fallback(self, data: FinancialData, rev_growth, profit_growth) -> dict:
        """Simple rule-based fundamental score when LLM unavailable."""
        score = 5.0
        strengths = []
        concerns = []

        if rev_growth is not None:
            if rev_growth >= 15:
                score += 1.5
                strengths.append(f"Strong revenue growth: {rev_growth:.1f}%")
            elif rev_growth >= 5:
                score += 0.5
                strengths.append(f"Positive revenue growth: {rev_growth:.1f}%")
            else:
                score -= 1.0
                concerns.append(f"Weak revenue growth: {rev_growth:.1f}%")

        if profit_growth is not None:
            if profit_growth >= 15:
                score += 1.5
                strengths.append(f"Strong profit growth: {profit_growth:.1f}%")
            elif profit_growth >= 5:
                score += 0.5
            else:
                score -= 1.0
                concerns.append(f"Weak profit growth: {profit_growth:.1f}%")

        score = round(min(max(score, 0.0), 10.0), 2)

        return {
            "score": score,
            "status": "completed_rule_based",
            "score_reasoning": "Rule-based fundamental score (LLM unavailable)",
            "strengths": strengths,
            "concerns": concerns,
            "key_metrics": [],
            "evidence_summary": "Fundamental analysis based on available financial data.",
        }
