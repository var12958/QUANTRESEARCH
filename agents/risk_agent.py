"""
Risk Analysis Agent.
Identifies and assesses company-specific risks with evidence.
Risk Score: 10 = LOW risk, 0 = VERY HIGH risk.
"""
from agents.base_agent import BaseAgent
from data.base_provider import CompanyInfo
from services.financial_service import FinancialService
from services.market_service import MarketService
from utils.prompts import RISK_ANALYSIS_PROMPT
from utils.source_tracker import SourceTracker
from loguru import logger


class RiskAgent(BaseAgent):
    AGENT_NAME = "risk"

    def __init__(self):
        super().__init__()
        self._financial = FinancialService()
        self._market = MarketService()

    def run(self, company: CompanyInfo, tracker: SourceTracker) -> dict:
        logger.info(f"[RiskAgent] Analyzing risks for {company.nse_ticker}")

        financial_data = self._financial.get_annual_financials(company.nse_ticker)
        price_data = self._market.get_price_data(company.nse_ticker)

        financial_text = self._financial.format_financial_for_llm(financial_data)
        price_text = self._market.format_price_for_llm(price_data)

        risk_data = f"Financial Data:\n{financial_text}\n\nMarket Data:\n{price_text}"

        prompt = RISK_ANALYSIS_PROMPT.format(
            company_name=company.company_name,
            nse_ticker=company.nse_ticker,
            sector=company.sector or "Unknown",
            risk_data=risk_data,
        )

        result = self._call_llm(prompt)
        if result is None:
            # Rule-based risk fallback
            from scoring.rules import _latest  # _safe_latest was the old (wrong) name
            de = _latest(financial_data.debt_to_equity)
            score = 6.0  # Default moderate
            risks = []
            if de and de >= 2.0:
                score -= 1.5
                risks.append({
                    "risk_type": "debt_risk",
                    "title": "High Debt Levels",
                    "description": f"Debt-to-equity is {de:.2f}x, indicating elevated financial leverage.",
                    "severity": "High" if de >= 3.0 else "Medium",
                    "evidence": f"D/E ratio: {de:.2f}x",
                    "source": "yfinance",
                })
            result = {
                "score": round(min(max(score, 0.0), 10.0), 2),
                "risk_level": "Moderate",
                "status": "completed_rule_based",
                "score_reasoning": "Rule-based risk score (LLM unavailable)",
                "risks": risks,
                "overall_risk_summary": "Risk assessment based on available financial data.",
            }
        else:
            result["status"] = "completed"

        logger.info(f"[RiskAgent] Score: {result.get('score', 'N/A')} ({result.get('risk_level', 'N/A')})")
        return result
