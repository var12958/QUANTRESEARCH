"""
Market service — wraps the market data provider.
"""
from data.market_provider import YFinanceMarketProvider
from data.base_provider import PriceData
from loguru import logger


class MarketService:
    def __init__(self):
        self._provider = YFinanceMarketProvider()

    def get_price_data(self, ticker: str) -> PriceData:
        logger.info(f"MarketService: fetching price data for {ticker}")
        return self._provider.get_price_data(ticker)

    def format_price_for_llm(self, data: PriceData) -> str:
        """Format PriceData as readable text for LLM prompts."""
        if data.error:
            return f"Price data unavailable: {data.error}"
        lines = [
            f"Current Price: ₹{data.current_price:,.2f}" if data.current_price else "Current Price: Unavailable",
            f"Market Cap: {data.market_cap_str or 'N/A'}",
            f"52-Week High: ₹{data.high_52w:,.2f}" if data.high_52w else "52-Week High: N/A",
            f"52-Week Low: ₹{data.low_52w:,.2f}" if data.low_52w else "52-Week Low: N/A",
            f"P/E Ratio: {data.pe_ratio:.2f}x" if data.pe_ratio else "P/E Ratio: N/A",
            f"P/B Ratio: {data.pb_ratio:.2f}x" if data.pb_ratio else "P/B Ratio: N/A",
            f"Beta: {data.beta:.2f}" if data.beta else "Beta: N/A",
            f"50-Day MA: ₹{data.ma_50:,.2f}" if data.ma_50 else "50-Day MA: N/A",
            f"200-Day MA: ₹{data.ma_200:,.2f}" if data.ma_200 else "200-Day MA: N/A",
            f"RSI (14): {data.rsi:.1f}" if data.rsi else "RSI: N/A",
            f"Dividend Yield: {data.dividend_yield*100:.2f}%" if data.dividend_yield else "Dividend Yield: N/A",
            f"Source: {data.source}",
        ]
        return "\n".join(lines)
