"""
Financial Statement Agent.
Analyzes income statement, balance sheet, and cash flow.
Detects mismatches and flags potential concerns.
"""

from agents.base_agent import BaseAgent
from data.base_provider import CompanyInfo
from services.financial_service import FinancialService
from utils.prompts import FINANCIAL_STATEMENT_PROMPT
from utils.source_tracker import SourceTracker, Evidence
from loguru import logger


class FinancialAgent(BaseAgent):
    AGENT_NAME = "financial"

    def __init__(self):
        super().__init__()
        self._service = FinancialService()

    def run(self, company: CompanyInfo, tracker: SourceTracker) -> dict:
        logger.info(f"[FinancialAgent] Analyzing {company.nse_ticker}")

        annual = self._service.get_annual_financials(company.nse_ticker)
        quarterly = self._service.get_quarterly_financials(company.nse_ticker)
        financial_text = self._service.format_financial_for_llm(annual)

        if annual.error and not any([annual.revenue, annual.net_profit, annual.total_debt]):
            return self._error_result(f"Financial statements unavailable: {annual.error}")

        prompt = FINANCIAL_STATEMENT_PROMPT.format(
            company_name=company.company_name,
            nse_ticker=company.nse_ticker,
            statement_data=financial_text,
        )

        result = self._call_llm(prompt)
        if result is None:
            result = self._rule_fallback(annual)
        else:
            result["status"] = "completed"

        tracker.add_evidence(Evidence(
            claim="Financial statements analyzed",
            value="Annual + Quarterly",
            source_name="yfinance / Screener.in",
            source_url="https://finance.yahoo.com",
            publication_date="Latest available",
            evidence_text=financial_text[:400],
            confidence=0.85,
            agent_name=self.AGENT_NAME,
        ))

        logger.info(f"[FinancialAgent] Score: {result.get('score', 'N/A')}")
        return result

    def _rule_fallback(self, data) -> dict:
        score = 5.5
        concerns = []
        strengths = []

        # Rule-based financial health fallback
        from scoring.rules import _latest, _growth_pct   # _safe_latest was the old name
        fcf = _latest(data.free_cash_flow)
        if fcf and fcf > 0:
            strengths.append("Positive free cash flow")
            score += 0.5

        de = _latest(data.debt_to_equity)
        if de is not None:
            if de <= 0.5:
                strengths.append(f"Low debt-to-equity ({de:.2f}x)")
                score += 1.0
            elif de >= 2.0:
                concerns.append(f"High debt-to-equity ({de:.2f}x)")
                score -= 1.0

        score = round(min(max(score, 0.0), 10.0), 2)
        return {
            "score": score,
            "status": "completed_rule_based",
            "score_reasoning": "Rule-based financial health score",
            "income_analysis": {"summary": "Data analyzed from yfinance", "key_observations": strengths},
            "balance_sheet_analysis": {"summary": "See debt metrics", "key_observations": []},
            "cashflow_analysis": {"summary": "See FCF", "key_observations": []},
            "mismatches": [],
            "strengths": strengths,
            "concerns": concerns,
        }
