"""
Rule-based green/red flag detection engine.
Detects flags from raw financial metrics without needing an LLM.
All thresholds are configurable via config.FLAG_THRESHOLDS.
"""

from __future__ import annotations
from typing import Optional

from loguru import logger

import config
from data.base_provider import FinancialData, PriceData
from utils.source_tracker import Flag, SourceTracker

T = config.FLAG_THRESHOLDS


def _growth_pct(series: Optional[list], periods: int = 1) -> Optional[float]:
    """Compute YoY growth % from a series."""
    if not series or len(series) < periods + 1:
        return None
    try:
        recent = series[-1]["value"]
        earlier = series[-(periods + 1)]["value"]
        if earlier and earlier != 0 and recent is not None:
            return round(((recent - earlier) / abs(earlier)) * 100, 2)
    except (IndexError, TypeError, ZeroDivisionError):
        return None
    return None


def _latest(series: Optional[list]) -> Optional[float]:
    """Get the latest value from a series."""
    if not series:
        return None
    for item in reversed(series):
        if item.get("value") is not None:
            return item["value"]
    return None


def _trend(series: Optional[list], periods: int = 3) -> Optional[str]:
    """
    Determine trend over last N periods: 'positive', 'negative', 'flat', 'mixed'.
    """
    if not series or len(series) < 2:
        return None
    vals = [s["value"] for s in series[-periods:] if s["value"] is not None]
    if len(vals) < 2:
        return None
    changes = [vals[i] - vals[i - 1] for i in range(1, len(vals))]
    pos = sum(1 for c in changes if c > 0)
    neg = sum(1 for c in changes if c < 0)
    if pos == len(changes):
        return "positive"
    elif neg == len(changes):
        return "negative"
    elif pos > neg:
        return "mostly_positive"
    elif neg > pos:
        return "mostly_negative"
    return "mixed"


class RuleEngine:
    """
    Applies configurable rule-based logic to detect green and red flags.
    Works without an LLM — pure numeric analysis.
    """

    AGENT_NAME = "rule_engine"

    def detect_flags(
        self,
        financial_data: FinancialData,
        price_data: Optional[PriceData],
        tracker: SourceTracker,
    ) -> list[Flag]:
        """
        Run all rules against available data.
        Returns list of Flags and also adds them to the tracker.
        """
        flags: list[Flag] = []
        flags.extend(self._check_revenue(financial_data))
        flags.extend(self._check_profit(financial_data))
        flags.extend(self._check_margins(financial_data))
        flags.extend(self._check_debt(financial_data))
        flags.extend(self._check_cashflow(financial_data))
        flags.extend(self._check_roe_roce(financial_data))
        if price_data:
            flags.extend(self._check_technical(price_data))

        for flag in flags:
            tracker.add_flag(flag)

        logger.info(
            f"Rule engine detected {sum(1 for f in flags if f.flag_type=='green')} green "
            f"and {sum(1 for f in flags if f.flag_type=='red')} red flags."
        )
        return flags

    # ── Revenue ────────────────────────────────────────────────────────────────

    def _check_revenue(self, data: FinancialData) -> list[Flag]:
        flags = []
        growth = _growth_pct(data.revenue)
        trend = _trend(data.revenue)

        if growth is not None:
            if growth >= T["revenue_growth_strong_pct"]:
                flags.append(Flag(
                    flag_type="green",
                    title=f"Strong Revenue Growth ({growth:.1f}%)",
                    reason=(
                        f"Revenue has grown by {growth:.1f}% compared to the previous period. "
                        "Consistent revenue growth suggests the company is expanding its business successfully."
                    ),
                    evidence=f"Revenue YoY growth: {growth:.1f}%",
                    source="yfinance financial data",
                    confidence=0.9,
                    agent_name=self.AGENT_NAME,
                    importance="high",
                ))
            elif growth < T["revenue_growth_concern_pct"]:
                flags.append(Flag(
                    flag_type="red",
                    title=f"Revenue Decline ({growth:.1f}%)",
                    reason=(
                        f"Revenue has fallen by {abs(growth):.1f}% compared to the previous period. "
                        "Falling revenue can indicate weakening demand or loss of market share."
                    ),
                    evidence=f"Revenue YoY growth: {growth:.1f}%",
                    source="yfinance financial data",
                    confidence=0.88,
                    agent_name=self.AGENT_NAME,
                    importance="high",
                ))
            elif T["revenue_growth_concern_pct"] <= growth < T["revenue_growth_weak_pct"]:
                flags.append(Flag(
                    flag_type="red",
                    title="Flat or Slowing Revenue Growth",
                    reason=(
                        f"Revenue growth is very low ({growth:.1f}%), which may indicate "
                        "slowing business momentum."
                    ),
                    evidence=f"Revenue YoY growth: {growth:.1f}%",
                    source="yfinance financial data",
                    confidence=0.75,
                    agent_name=self.AGENT_NAME,
                    importance="medium",
                ))

        if trend in ("positive", "mostly_positive") and growth and growth > 0:
            flags.append(Flag(
                flag_type="green",
                title="Consistent Revenue Growth Trend",
                reason="Revenue has been consistently growing across multiple recent periods.",
                evidence=f"Revenue trend: {trend}",
                source="yfinance financial data",
                confidence=0.82,
                agent_name=self.AGENT_NAME,
                importance="medium",
            ))

        return flags

    # ── Profit ─────────────────────────────────────────────────────────────────

    def _check_profit(self, data: FinancialData) -> list[Flag]:
        flags = []
        growth = _growth_pct(data.net_profit)

        if growth is not None:
            if growth >= T["profit_growth_strong_pct"]:
                flags.append(Flag(
                    flag_type="green",
                    title=f"Strong Profit Growth ({growth:.1f}%)",
                    reason=(
                        f"Net profit has grown by {growth:.1f}% year-over-year. "
                        "Rising profits mean the company is generating more earnings for shareholders."
                    ),
                    evidence=f"Net profit YoY growth: {growth:.1f}%",
                    source="yfinance financial data",
                    confidence=0.9,
                    agent_name=self.AGENT_NAME,
                    importance="high",
                ))
            elif growth < T["profit_growth_concern_pct"]:
                flags.append(Flag(
                    flag_type="red",
                    title=f"Profit Decline ({growth:.1f}%)",
                    reason=(
                        f"Net profit has fallen by {abs(growth):.1f}% year-over-year. "
                        "Declining profits may signal cost pressures or weakening business."
                    ),
                    evidence=f"Net profit YoY growth: {growth:.1f}%",
                    source="yfinance financial data",
                    confidence=0.88,
                    agent_name=self.AGENT_NAME,
                    importance="high",
                ))

        return flags

    # ── Margins ────────────────────────────────────────────────────────────────

    def _check_margins(self, data: FinancialData) -> list[Flag]:
        flags = []

        # Net margin trend
        net_margin_growth = _growth_pct(data.net_margin)
        if net_margin_growth is not None:
            if net_margin_growth >= T["margin_improvement_strong_pct"]:
                flags.append(Flag(
                    flag_type="green",
                    title="Improving Net Profit Margins",
                    reason=(
                        "The company's net profit margin has improved, meaning it is keeping more "
                        "of each rupee of revenue as profit. This is a sign of operational efficiency."
                    ),
                    evidence=f"Net margin improvement: {net_margin_growth:.1f}%",
                    source="yfinance financial data",
                    confidence=0.85,
                    agent_name=self.AGENT_NAME,
                    importance="medium",
                ))
            elif net_margin_growth <= T["margin_decline_concern_pct"]:
                flags.append(Flag(
                    flag_type="red",
                    title="Declining Net Profit Margins",
                    reason=(
                        "The company's net profit margin has declined, meaning it is keeping less "
                        "of each rupee of revenue as profit. This could indicate rising costs or pricing pressure."
                    ),
                    evidence=f"Net margin decline: {net_margin_growth:.1f}%",
                    source="yfinance financial data",
                    confidence=0.85,
                    agent_name=self.AGENT_NAME,
                    importance="medium",
                ))

        # Revenue up but profit down — mismatch
        rev_growth = _growth_pct(data.revenue)
        prof_growth = _growth_pct(data.net_profit)
        if rev_growth is not None and prof_growth is not None:
            if rev_growth > 5 and prof_growth < -5:
                flags.append(Flag(
                    flag_type="red",
                    title="Revenue Growing But Profits Falling",
                    reason=(
                        f"Revenue is growing ({rev_growth:.1f}%) but profits are declining ({prof_growth:.1f}%). "
                        "This mismatch suggests rising costs or one-time charges that are eating into profits. "
                        "This is a potential concern requiring further investigation."
                    ),
                    evidence=f"Revenue growth: {rev_growth:.1f}%, Profit growth: {prof_growth:.1f}%",
                    source="yfinance financial data",
                    confidence=0.80,
                    agent_name=self.AGENT_NAME,
                    importance="high",
                ))

        return flags

    # ── Debt ───────────────────────────────────────────────────────────────────

    def _check_debt(self, data: FinancialData) -> list[Flag]:
        flags = []

        # Debt/Equity ratio
        de_latest = _latest(data.debt_to_equity)
        if de_latest is not None:
            if de_latest <= T["de_ratio_healthy"]:
                flags.append(Flag(
                    flag_type="green",
                    title=f"Low Debt-to-Equity Ratio ({de_latest:.2f}x)",
                    reason=(
                        f"The company has a low debt-to-equity ratio of {de_latest:.2f}x. "
                        "This means the company relies more on its own money (equity) than borrowed money (debt), "
                        "which is generally safer."
                    ),
                    evidence=f"D/E ratio: {de_latest:.2f}x",
                    source="yfinance financial data",
                    confidence=0.9,
                    agent_name=self.AGENT_NAME,
                    importance="medium",
                ))
            elif de_latest >= T["de_ratio_high"]:
                flags.append(Flag(
                    flag_type="red",
                    title=f"Very High Debt-to-Equity Ratio ({de_latest:.2f}x)",
                    reason=(
                        f"The debt-to-equity ratio is very high at {de_latest:.2f}x. "
                        "This means the company has significantly more debt than equity, "
                        "which increases financial risk especially if interest rates rise or business slows."
                    ),
                    evidence=f"D/E ratio: {de_latest:.2f}x",
                    source="yfinance financial data",
                    confidence=0.88,
                    agent_name=self.AGENT_NAME,
                    importance="high",
                ))
            elif de_latest >= T["de_ratio_concern"]:
                flags.append(Flag(
                    flag_type="red",
                    title=f"Elevated Debt-to-Equity Ratio ({de_latest:.2f}x)",
                    reason=(
                        f"The debt-to-equity ratio of {de_latest:.2f}x is elevated. "
                        "While not extreme, high debt can be a concern if business conditions worsen."
                    ),
                    evidence=f"D/E ratio: {de_latest:.2f}x",
                    source="yfinance financial data",
                    confidence=0.78,
                    agent_name=self.AGENT_NAME,
                    importance="medium",
                ))

        # Debt trend
        debt_growth = _growth_pct(data.total_debt)
        if debt_growth is not None and debt_growth > 20:
            flags.append(Flag(
                flag_type="red",
                title=f"Rapidly Rising Debt ({debt_growth:.1f}% increase)",
                reason=(
                    f"Total debt has increased by {debt_growth:.1f}% compared to the previous period. "
                    "Rapidly increasing debt can put pressure on future cash flows and increases financial risk."
                ),
                evidence=f"Total debt YoY growth: {debt_growth:.1f}%",
                source="yfinance financial data",
                confidence=0.82,
                agent_name=self.AGENT_NAME,
                importance="medium",
            ))
        elif debt_growth is not None and debt_growth < -10:
            flags.append(Flag(
                flag_type="green",
                title=f"Debt Reduction ({abs(debt_growth):.1f}% decline)",
                reason=(
                    f"Total debt has decreased by {abs(debt_growth):.1f}%. "
                    "Reducing debt improves financial stability and reduces interest burden."
                ),
                evidence=f"Total debt YoY change: {debt_growth:.1f}%",
                source="yfinance financial data",
                confidence=0.85,
                agent_name=self.AGENT_NAME,
                importance="medium",
            ))

        return flags

    # ── Cash Flow ──────────────────────────────────────────────────────────────

    def _check_cashflow(self, data: FinancialData) -> list[Flag]:
        flags = []

        fcf_latest = _latest(data.free_cash_flow)
        if fcf_latest is not None:
            if fcf_latest > 0:
                flags.append(Flag(
                    flag_type="green",
                    title="Positive Free Cash Flow",
                    reason=(
                        "The company is generating positive free cash flow, meaning it is producing "
                        "more cash than it spends on operations and investments. This gives the company "
                        "financial flexibility."
                    ),
                    evidence=f"Free cash flow: {fcf_latest:,.0f}",
                    source="yfinance financial data",
                    confidence=0.87,
                    agent_name=self.AGENT_NAME,
                    importance="medium",
                ))
            else:
                flags.append(Flag(
                    flag_type="red",
                    title="Negative Free Cash Flow",
                    reason=(
                        "The company's free cash flow is negative, meaning it is spending more than "
                        "it generates. While this can be acceptable for growing companies investing heavily, "
                        "sustained negative FCF is a concern."
                    ),
                    evidence=f"Free cash flow: {fcf_latest:,.0f}",
                    source="yfinance financial data",
                    confidence=0.80,
                    agent_name=self.AGENT_NAME,
                    importance="medium",
                ))

        # Profit up but OCF down — mismatch
        prof_growth = _growth_pct(data.net_profit)
        ocf_growth = _growth_pct(data.operating_cash_flow)
        if prof_growth is not None and ocf_growth is not None:
            if prof_growth > 10 and ocf_growth < -10:
                flags.append(Flag(
                    flag_type="red",
                    title="Profit Rising But Operating Cash Flow Declining",
                    reason=(
                        f"Net profit is growing ({prof_growth:.1f}%) but operating cash flow is declining ({ocf_growth:.1f}%). "
                        "This mismatch is a potential concern — it could mean profits include non-cash items "
                        "or receivables are building up. Further investigation is warranted."
                    ),
                    evidence=f"Profit growth: {prof_growth:.1f}%, OCF growth: {ocf_growth:.1f}%",
                    source="yfinance financial data",
                    confidence=0.78,
                    agent_name=self.AGENT_NAME,
                    importance="high",
                ))

        return flags

    # ── ROE / ROCE ─────────────────────────────────────────────────────────────

    def _check_roe_roce(self, data: FinancialData) -> list[Flag]:
        flags = []

        roe_latest = _latest(data.roe)
        if roe_latest is not None:
            if roe_latest >= T["roe_strong_pct"]:
                flags.append(Flag(
                    flag_type="green",
                    title=f"Strong Return on Equity ({roe_latest:.1f}%)",
                    reason=(
                        f"ROE of {roe_latest:.1f}% means the company generates ₹{roe_latest:.1f} "
                        f"of profit for every ₹100 of shareholders' money. This is considered strong."
                    ),
                    evidence=f"ROE: {roe_latest:.1f}%",
                    source="yfinance financial data",
                    confidence=0.88,
                    agent_name=self.AGENT_NAME,
                    importance="medium",
                ))
            elif roe_latest < T["roe_concern_pct"]:
                flags.append(Flag(
                    flag_type="red",
                    title=f"Low Return on Equity ({roe_latest:.1f}%)",
                    reason=(
                        f"ROE of {roe_latest:.1f}% is below the typical benchmark of {T['roe_concern_pct']}%. "
                        "Low ROE suggests the company is not using shareholder capital efficiently."
                    ),
                    evidence=f"ROE: {roe_latest:.1f}%",
                    source="yfinance financial data",
                    confidence=0.80,
                    agent_name=self.AGENT_NAME,
                    importance="medium",
                ))

        roce_latest = _latest(data.roce)
        if roce_latest is not None:
            if roce_latest >= T["roce_strong_pct"]:
                flags.append(Flag(
                    flag_type="green",
                    title=f"Strong Return on Capital Employed ({roce_latest:.1f}%)",
                    reason=(
                        f"ROCE of {roce_latest:.1f}% shows the company is generating strong returns "
                        "from all the capital it uses (equity + debt). Higher ROCE is generally better."
                    ),
                    evidence=f"ROCE: {roce_latest:.1f}%",
                    source="screener.in / yfinance",
                    confidence=0.85,
                    agent_name=self.AGENT_NAME,
                    importance="medium",
                ))

        return flags

    # ── Technical ──────────────────────────────────────────────────────────────

    def _check_technical(self, data: PriceData) -> list[Flag]:
        flags = []

        if data.current_price and data.ma_50:
            if data.current_price > data.ma_50:
                flags.append(Flag(
                    flag_type="green",
                    title="Price Above 50-Day Moving Average",
                    reason=(
                        f"The stock price (₹{data.current_price:,.0f}) is above its 50-day moving average "
                        f"(₹{data.ma_50:,.0f}), which is generally a positive short-term technical signal."
                    ),
                    evidence=f"Price: {data.current_price}, MA50: {data.ma_50}",
                    source="yfinance market data",
                    confidence=0.75,
                    agent_name=self.AGENT_NAME,
                    importance="low",
                ))
            else:
                flags.append(Flag(
                    flag_type="red",
                    title="Price Below 50-Day Moving Average",
                    reason=(
                        f"The stock price (₹{data.current_price:,.0f}) is below its 50-day moving average "
                        f"(₹{data.ma_50:,.0f}), which can indicate short-term weakness in the stock."
                    ),
                    evidence=f"Price: {data.current_price}, MA50: {data.ma_50}",
                    source="yfinance market data",
                    confidence=0.70,
                    agent_name=self.AGENT_NAME,
                    importance="low",
                ))

        if data.rsi:
            if data.rsi > 70:
                flags.append(Flag(
                    flag_type="red",
                    title=f"Overbought RSI ({data.rsi:.0f})",
                    reason=(
                        f"The RSI (Relative Strength Index) is {data.rsi:.0f}, above 70, which suggests "
                        "the stock may be overbought in the short term. This does not necessarily mean "
                        "the stock will fall, but momentum may slow."
                    ),
                    evidence=f"RSI: {data.rsi:.1f}",
                    source="yfinance market data",
                    confidence=0.65,
                    agent_name=self.AGENT_NAME,
                    importance="low",
                ))
            elif data.rsi < 30:
                flags.append(Flag(
                    flag_type="green",
                    title=f"Oversold RSI ({data.rsi:.0f})",
                    reason=(
                        f"The RSI is {data.rsi:.0f}, below 30, suggesting the stock may be oversold. "
                        "This can sometimes indicate a potential buying opportunity, but context matters."
                    ),
                    evidence=f"RSI: {data.rsi:.1f}",
                    source="yfinance market data",
                    confidence=0.60,
                    agent_name=self.AGENT_NAME,
                    importance="low",
                ))

        return flags
