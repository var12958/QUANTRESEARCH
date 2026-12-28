"""
Valuation Agent.
Assesses whether current valuation is Attractive, Fair, or Expensive.
"""
from agents.base_agent import BaseAgent
from data.base_provider import CompanyInfo
from services.financial_service import FinancialService
from services.market_service import MarketService
from utils.prompts import VALUATION_PROMPT
from utils.source_tracker import SourceTracker
from loguru import logger


class ValuationAgent(BaseAgent):
    AGENT_NAME = "valuation"

    def __init__(self):
        super().__init__()
        self._financial = FinancialService()
        self._market = MarketService()

    def run(self, company: CompanyInfo, tracker: SourceTracker) -> dict:
        logger.info(f"[ValuationAgent] Analyzing valuation for {company.nse_ticker}")

        financial_data = self._financial.get_annual_financials(company.nse_ticker)
        price_data = self._market.get_price_data(company.nse_ticker)

        pe = price_data.pe_ratio
        pb = price_data.pb_ratio
        price = price_data.current_price

        valuation_text = (
            f"Current Price: ₹{price:,.2f}\n" if price else "Current Price: N/A\n"
        )
        valuation_text += (
            f"P/E Ratio: {pe:.2f}x\n" if pe else "P/E Ratio: N/A\n"
        )
        valuation_text += (
            f"P/B Ratio: {pb:.2f}x\n" if pb else "P/B Ratio: N/A\n"
        )
        valuation_text += f"Sector: {company.sector or 'Unknown'}\n"
        valuation_text += f"\nFinancial Data:\n{self._financial.format_financial_for_llm(financial_data)}"

        prompt = VALUATION_PROMPT.format(
            company_name=company.company_name,
            nse_ticker=company.nse_ticker,
            sector=company.sector or "Unknown",
            valuation_data=valuation_text,
        )

        result = self._call_llm(prompt)
        if result is None:
            # Simple rule-based fallback
            score = 5.0
            assessment = "Fair"
            metrics = []
            if pe:
                metrics.append({
                    "metric": "P/E Ratio",
                    "current_value": f"{pe:.1f}x",
                    "historical_range": "N/A",
                    "status": "Above average" if pe > 25 else "Moderate",
                    "explanation": (
                        f"The market pays ₹{pe:.1f} for every ₹1 of earnings. "
                        f"{'This appears elevated.' if pe > 25 else 'This appears moderate.'}"
                    ),
                })
                if pe > 40:
                    score = 4.0
                    assessment = "Expensive"
                elif pe < 15:
                    score = 7.0
                    assessment = "Attractive"
            result = {
                "score": score,
                "assessment": assessment,
                "status": "completed_rule_based",
                "score_reasoning": f"Rule-based valuation. P/E: {pe}",
                "metrics": metrics,
                "overall_summary": f"Valuation appears {assessment.lower()} based on available metrics.",
                "concerns": ["Detailed historical comparison unavailable"] if pe and pe > 30 else [],
                "positives": [],
            }
        else:
            result["status"] = "completed"

        logger.info(f"[ValuationAgent] Score: {result.get('score', 'N/A')} ({result.get('assessment', 'N/A')})")
        return result
