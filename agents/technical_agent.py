"""
Technical Analysis Agent.
Analyzes price trends, moving averages, RSI, and support/resistance.
Supporting information only — NOT a price predictor.
"""
from agents.base_agent import BaseAgent
from data.base_provider import CompanyInfo
from services.market_service import MarketService
from utils.prompts import TECHNICAL_ANALYSIS_PROMPT
from utils.source_tracker import SourceTracker
from loguru import logger


class TechnicalAgent(BaseAgent):
    AGENT_NAME = "technical"

    def __init__(self):
        super().__init__()
        self._market = MarketService()

    def run(self, company: CompanyInfo, tracker: SourceTracker) -> dict:
        logger.info(f"[TechnicalAgent] Analyzing technical data for {company.nse_ticker}")

        price_data = self._market.get_price_data(company.nse_ticker)

        if price_data.error:
            return {
                "score": 5.0,
                "status": "failed",
                "overall_condition": "Neutral",
                "score_reasoning": f"Technical data unavailable: {price_data.error}",
                "indicators": [],
                "support_levels": [],
                "resistance_levels": [],
                "summary": "Technical data could not be retrieved.",
                "caveat": "Technical analysis not available. Remaining analysis is unaffected.",
            }

        technical_text = self._market.format_price_for_llm(price_data)

        # Add price history summary if available
        if price_data.price_history is not None and not price_data.price_history.empty:
            hist = price_data.price_history
            recent_close = hist["Close"].iloc[-1]
            start_close = hist["Close"].iloc[0]
            pct_change = ((recent_close - start_close) / start_close) * 100
            technical_text += f"\n1-Year Price Change: {pct_change:.1f}%"
            technical_text += f"\n1-Year High: ₹{hist['High'].max():,.2f}"
            technical_text += f"\n1-Year Low: ₹{hist['Low'].min():,.2f}"

        prompt = TECHNICAL_ANALYSIS_PROMPT.format(
            company_name=company.company_name,
            nse_ticker=company.nse_ticker,
            technical_data=technical_text,
        )

        result = self._call_llm(prompt)
        if result is None:
            # Rule-based technical fallback
            result = self._rule_fallback(price_data)
        else:
            result["status"] = "completed"

        logger.info(f"[TechnicalAgent] Score: {result.get('score', 'N/A')}")
        return result

    def _rule_fallback(self, price_data) -> dict:
        score = 5.0
        condition = "Neutral"
        indicators = []

        p = price_data.current_price
        ma50 = price_data.ma_50
        ma200 = price_data.ma_200
        rsi = price_data.rsi

        if p and ma50:
            above = p > ma50
            indicators.append({
                "name": "50-Day Moving Average",
                "value": f"₹{ma50:,.2f}",
                "status": f"Price {'above' if above else 'below'} 50-day MA",
                "interpretation": (
                    "Short-term momentum is positive." if above
                    else "Short-term momentum is weak."
                ),
                "bullish": above,
            })
            score += 1.0 if above else -1.0

        if p and ma200:
            above = p > ma200
            indicators.append({
                "name": "200-Day Moving Average",
                "value": f"₹{ma200:,.2f}",
                "status": f"Price {'above' if above else 'below'} 200-day MA",
                "interpretation": (
                    "Long-term trend is positive." if above
                    else "Long-term trend is weak."
                ),
                "bullish": above,
            })
            score += 1.0 if above else -1.0

        if rsi:
            indicators.append({
                "name": "RSI (14)",
                "value": f"{rsi:.1f}",
                "status": "Overbought" if rsi > 70 else ("Oversold" if rsi < 30 else "Neutral"),
                "interpretation": (
                    "RSI above 70 suggests possible overbought conditions." if rsi > 70
                    else ("RSI below 30 suggests possible oversold conditions." if rsi < 30
                          else "RSI is in a neutral range.")
                ),
                "bullish": 30 <= rsi <= 60,
            })

        score = round(min(max(score, 0.0), 10.0), 2)
        if score >= 6.5:
            condition = "Positive"
        elif score <= 4.0:
            condition = "Weak"

        return {
            "score": score,
            "overall_condition": condition,
            "status": "completed_rule_based",
            "score_reasoning": "Rule-based technical analysis",
            "indicators": indicators,
            "support_levels": [],
            "resistance_levels": [],
            "summary": f"Technical condition: {condition}. Based on moving averages and RSI.",
            "caveat": "Technical analysis shows current market conditions, not future price predictions.",
        }
