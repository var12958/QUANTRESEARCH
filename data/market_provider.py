"""
yfinance-based market data provider for Indian stocks (NSE/BSE).
Fetches current price, technical indicators, and historical price data.
"""

from __future__ import annotations
import traceback
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

import config
from data.base_provider import BaseMarketProvider, PriceData
from utils.cache import cached

try:
    import yfinance as yf
    _YFINANCE_AVAILABLE = True
except ImportError:
    _YFINANCE_AVAILABLE = False
    logger.warning("yfinance not installed. Market data will be unavailable.")


def _format_market_cap(value: Optional[float]) -> Optional[str]:
    """Format market cap as Indian-style string (Cr, L Cr). Uses Rs. prefix for terminal safety."""
    if value is None:
        return None
    crore = value / 1e7
    sym = "Rs."          # ASCII-safe; UI renders ₹ via HTML directly
    if crore >= 1_00_000:
        return f"{sym}{crore/1_00_000:.2f} L Cr"
    elif crore >= 1_000:
        return f"{sym}{crore/1_000:.2f} K Cr"
    else:
        return f"{sym}{crore:.0f} Cr"


def _compute_rsi(prices: pd.Series, period: int = 14) -> Optional[float]:
    """Compute RSI for a price series."""
    try:
        delta = prices.diff()
        gain = delta.where(delta > 0, 0.0).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0.0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return round(float(rsi.iloc[-1]), 2)
    except Exception:
        return None


class YFinanceMarketProvider(BaseMarketProvider):
    """
    Fetches market data via yfinance for NSE/BSE-listed stocks.
    Uses '.NS' suffix for NSE, '.BO' suffix for BSE.
    """

    def is_available(self) -> bool:
        return _YFINANCE_AVAILABLE

    @cached(ttl=config.CACHE_TTL_FINANCIAL, key_prefix="market_price")
    def get_price_data(self, ticker: str) -> PriceData:
        """Fetch comprehensive price and technical data for a ticker."""
        if not _YFINANCE_AVAILABLE:
            return PriceData(ticker=ticker, error="yfinance not installed", source="yfinance")

        yf_ticker = ticker if ticker.endswith((".NS", ".BO")) else ticker + config.YFINANCE_NS_SUFFIX
        logger.info(f"Fetching price data for {yf_ticker} via yfinance")

        try:
            stock = yf.Ticker(yf_ticker)
            info = stock.info or {}

            # Fallback to BSE if NSE fails
            if not info.get("currentPrice") and not info.get("regularMarketPrice"):
                logger.warning(f"{yf_ticker} NSE lookup returned empty — trying BSE (.BO)")
                bse_ticker = ticker + config.YFINANCE_BO_SUFFIX
                stock = yf.Ticker(bse_ticker)
                info = stock.info or {}
                yf_ticker = bse_ticker

            current_price = (
                info.get("currentPrice")
                or info.get("regularMarketPrice")
                or info.get("previousClose")
            )

            # Historical price data (1 year)
            hist = stock.history(period="1y")

            # Moving averages
            ma_50: Optional[float] = None
            ma_200: Optional[float] = None
            rsi: Optional[float] = None

            if hist is not None and not hist.empty:
                close_prices = hist["Close"]
                if len(close_prices) >= 50:
                    ma_50 = round(float(close_prices.rolling(50).mean().iloc[-1]), 2)
                if len(close_prices) >= 200:
                    ma_200 = round(float(close_prices.rolling(200).mean().iloc[-1]), 2)
                if len(close_prices) >= 14:
                    rsi = _compute_rsi(close_prices)

            market_cap = info.get("marketCap")

            return PriceData(
                ticker=ticker,
                current_price=current_price,
                currency="INR",
                open_price=info.get("open") or info.get("regularMarketOpen"),
                high_52w=info.get("fiftyTwoWeekHigh"),
                low_52w=info.get("fiftyTwoWeekLow"),
                volume=info.get("volume") or info.get("regularMarketVolume"),
                market_cap=market_cap,
                market_cap_str=_format_market_cap(market_cap),
                pe_ratio=info.get("trailingPE") or info.get("forwardPE"),
                pb_ratio=info.get("priceToBook"),
                dividend_yield=info.get("dividendYield"),
                beta=info.get("beta"),
                price_history=hist,
                ma_50=ma_50,
                ma_200=ma_200,
                rsi=rsi,
                retrieved_at=datetime.now().isoformat(),
                source=f"yfinance ({yf_ticker})",
            )

        except Exception as e:
            logger.error(f"Error fetching price data for {ticker}: {e}\n{traceback.format_exc()}")
            return PriceData(
                ticker=ticker,
                error=str(e),
                source="yfinance",
            )
