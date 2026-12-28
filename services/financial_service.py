"""
Financial service — fetches, transforms, and formats financial data.
"""

from __future__ import annotations
from typing import Optional
from loguru import logger

import config
from data.financial_provider import CompositeFinancialProvider
from data.base_provider import FinancialData


class FinancialService:
    """High-level financial data service used by agents."""

    def __init__(self):
        self._provider = CompositeFinancialProvider()

    def get_annual_financials(self, ticker: str) -> FinancialData:
        """Get annual financial data for a ticker."""
        logger.info(f"FinancialService: fetching annual data for {ticker}")
        return self._provider.get_financials(ticker, period="annual")

    def get_quarterly_financials(self, ticker: str) -> FinancialData:
        """Get quarterly financial data for a ticker."""
        logger.info(f"FinancialService: fetching quarterly data for {ticker}")
        return self._provider.get_financials(ticker, period="quarterly")

    def compute_growth_rate(self, series: Optional[list], periods: int = 1) -> Optional[float]:
        """
        Compute percentage growth from a time series.
        Series: list of {"period": str, "value": float}
        """
        if not series or len(series) < 2:
            return None
        try:
            recent = series[-1]["value"]
            earlier = series[-(periods + 1)]["value"]
            if earlier and earlier != 0 and recent is not None:
                return round(((recent - earlier) / abs(earlier)) * 100, 2)
        except (IndexError, TypeError, ZeroDivisionError):
            return None
        return None

    def format_financial_for_llm(self, data: FinancialData) -> str:
        """Format FinancialData as readable text for LLM prompts."""
        lines = [f"Financial Data for {data.ticker} ({data.period_type}):"]
        lines.append(f"Source: {data.source}")
        lines.append(f"Currency: {data.currency}")
        lines.append("")

        def _fmt_series(name: str, series: Optional[list]) -> str:
            if not series:
                return f"{name}: Data unavailable"
            entries = " | ".join(
                f"{e['period']}: {e['value']:,.0f}" if e["value"] is not None else f"{e['period']}: N/A"
                for e in series[-4:]  # Last 4 periods
            )
            return f"{name}: {entries}"

        sections = [
            ("Revenue", data.revenue),
            ("Net Profit", data.net_profit),
            ("EBITDA", data.ebitda),
            ("EPS", data.eps),
            ("Net Margin (%)", data.net_margin),
            ("EBITDA Margin (%)", data.ebitda_margin),
            ("Total Debt", data.total_debt),
            ("Total Equity", data.total_equity),
            ("Cash", data.cash),
            ("ROE (%)", data.roe),
            ("ROCE (%)", data.roce),
            ("Debt/Equity", data.debt_to_equity),
            ("Operating Cash Flow", data.operating_cash_flow),
            ("Free Cash Flow", data.free_cash_flow),
        ]
        for name, series in sections:
            lines.append(_fmt_series(name, series))

        if data.error:
            lines.append(f"\nData Error: {data.error}")

        return "\n".join(lines)
