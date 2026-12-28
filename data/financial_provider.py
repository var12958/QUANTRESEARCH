"""
Financial data provider: yfinance + Screener.in web scraping.
yfinance provides income statement, balance sheet, and cash flow data.
Screener.in provides additional Indian-specific metrics.
"""

from __future__ import annotations
import re
import traceback
from typing import Optional

import pandas as pd
import requests
from bs4 import BeautifulSoup
from loguru import logger

import config
from data.base_provider import BaseFinancialProvider, FinancialData
from utils.cache import cached

try:
    import yfinance as yf
    _YFINANCE_AVAILABLE = True
except ImportError:
    _YFINANCE_AVAILABLE = False


def _safe_float(value) -> Optional[float]:
    """Safely convert any value to float."""
    try:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return None
        return float(value)
    except (ValueError, TypeError):
        return None


def _df_to_series_list(df: Optional[pd.DataFrame], row_name: str) -> Optional[list]:
    """
    Extract a time series from a yfinance DataFrame.
    Returns list of {"period": str, "value": float} dicts.
    """
    if df is None or df.empty:
        return None
    # Try to find row by partial case-insensitive name match
    matches = [i for i in df.index if row_name.lower() in str(i).lower()]
    if not matches:
        return None
    row = df.loc[matches[0]]
    result = []
    for col in df.columns:
        val = _safe_float(row[col])
        period = str(col)[:10] if hasattr(col, "__str__") else str(col)
        result.append({"period": period, "value": val})
    return list(reversed(result))  # oldest first


def _compute_margin(profit_series: Optional[list], revenue_series: Optional[list]) -> Optional[list]:
    """Compute margin % from profit and revenue series."""
    if not profit_series or not revenue_series:
        return None
    result = []
    for p, r in zip(profit_series, revenue_series):
        if r["value"] and r["value"] != 0 and p["value"] is not None:
            margin = (p["value"] / r["value"]) * 100
            result.append({"period": p["period"], "value": round(margin, 2)})
        else:
            result.append({"period": p["period"], "value": None})
    return result


class YFinanceFinancialProvider(BaseFinancialProvider):
    """Fetches financial statements via yfinance for Indian stocks."""

    def is_available(self) -> bool:
        return _YFINANCE_AVAILABLE

    @cached(ttl=config.CACHE_TTL_FINANCIAL, key_prefix="financials_yf")
    def get_financials(self, ticker: str, period: str = "annual") -> FinancialData:
        if not _YFINANCE_AVAILABLE:
            return FinancialData(ticker=ticker, error="yfinance not installed")

        yf_ticker = ticker if ticker.endswith((".NS", ".BO")) else ticker + config.YFINANCE_NS_SUFFIX
        logger.info(f"Fetching financials for {yf_ticker} via yfinance (period={period})")

        try:
            stock = yf.Ticker(yf_ticker)
            info = stock.info or {}

            if period == "annual":
                income = stock.financials
                balance = stock.balance_sheet
                cashflow = stock.cashflow
            else:
                income = stock.quarterly_financials
                balance = stock.quarterly_balance_sheet
                cashflow = stock.quarterly_cashflow

            # Defensive: if all are empty, try BSE
            if (income is None or income.empty) and (balance is None or balance.empty):
                logger.warning(f"Empty financials from NSE for {ticker} — trying BSE")
                bse_ticker = ticker + config.YFINANCE_BO_SUFFIX
                stock = yf.Ticker(bse_ticker)
                if period == "annual":
                    income = stock.financials
                    balance = stock.balance_sheet
                    cashflow = stock.cashflow
                else:
                    income = stock.quarterly_financials
                    balance = stock.quarterly_balance_sheet
                    cashflow = stock.quarterly_cashflow

            # Extract series
            revenue = _df_to_series_list(income, "Total Revenue")
            net_profit = _df_to_series_list(income, "Net Income")
            ebitda = _df_to_series_list(income, "EBITDA")
            ebit = _df_to_series_list(income, "EBIT")
            gross_profit = _df_to_series_list(income, "Gross Profit")
            eps = _df_to_series_list(income, "Diluted EPS")

            total_debt = _df_to_series_list(balance, "Total Debt")
            total_equity = _df_to_series_list(balance, "Stockholders Equity")
            total_assets = _df_to_series_list(balance, "Total Assets")
            cash = _df_to_series_list(balance, "Cash And Cash Equivalents")

            op_cf = _df_to_series_list(cashflow, "Operating Cash Flow")
            inv_cf = _df_to_series_list(cashflow, "Investing Cash Flow")
            fin_cf = _df_to_series_list(cashflow, "Financing Cash Flow")
            fcf = _df_to_series_list(cashflow, "Free Cash Flow")

            # Compute margins
            net_margin = _compute_margin(net_profit, revenue)
            ebitda_margin = _compute_margin(ebitda, revenue)

            # ROE and D/E from info or computed
            roe = None
            if info.get("returnOnEquity"):
                roe = [{"period": "TTM", "value": round(info["returnOnEquity"] * 100, 2)}]

            debt_to_equity = None
            if info.get("debtToEquity"):
                debt_to_equity = [{"period": "TTM", "value": round(info["debtToEquity"] / 100, 2)}]

            return FinancialData(
                ticker=ticker,
                revenue=revenue,
                net_profit=net_profit,
                ebitda=ebitda,
                ebit=ebit,
                eps=eps,
                gross_profit=gross_profit,
                net_margin=net_margin,
                ebitda_margin=ebitda_margin,
                total_assets=total_assets,
                total_debt=total_debt,
                total_equity=total_equity,
                cash=cash,
                roe=roe,
                debt_to_equity=debt_to_equity,
                operating_cash_flow=op_cf,
                investing_cash_flow=inv_cf,
                financing_cash_flow=fin_cf,
                free_cash_flow=fcf,
                income_stmt_df=income,
                balance_sheet_df=balance,
                cashflow_df=cashflow,
                currency="INR",
                period_type=period,
                source=f"yfinance ({yf_ticker})",
            )

        except Exception as e:
            logger.error(f"Financial data error for {ticker}: {e}\n{traceback.format_exc()}")
            return FinancialData(ticker=ticker, error=str(e), source="yfinance")


class ScreenerFinancialProvider(BaseFinancialProvider):
    """
    Fetches additional financial metrics from Screener.in (web scraping).
    Screener.in has richer Indian-specific data including ROCE, quarterly results.
    This provider supplements yfinance data — it is NOT the primary source.
    """

    BASE_URL = "https://www.screener.in/company"
    HEADERS = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
    }

    def is_available(self) -> bool:
        try:
            r = requests.get("https://www.screener.in", timeout=5, headers=self.HEADERS)
            return r.status_code == 200
        except Exception:
            return False

    @cached(ttl=config.CACHE_TTL_FINANCIAL, key_prefix="financials_screener")
    def get_financials(self, ticker: str, period: str = "annual") -> FinancialData:
        """Scrape Screener.in for additional financial metrics."""
        url = f"{self.BASE_URL}/{ticker}/consolidated/"
        logger.info(f"Scraping Screener.in for {ticker}: {url}")
        try:
            resp = requests.get(url, headers=self.HEADERS, timeout=15)
            if resp.status_code == 404:
                # Try standalone
                url = f"{self.BASE_URL}/{ticker}/"
                resp = requests.get(url, headers=self.HEADERS, timeout=15)

            if resp.status_code != 200:
                logger.warning(f"Screener.in returned {resp.status_code} for {ticker}")
                return FinancialData(
                    ticker=ticker,
                    error=f"Screener.in returned {resp.status_code}",
                    source="screener.in",
                )

            soup = BeautifulSoup(resp.text, "html.parser")
            data = FinancialData(ticker=ticker, source=f"screener.in ({url})")

            # Extract key ratios from the ratios section
            ratios_section = soup.find("section", id="ratios")
            if ratios_section:
                roe_li = ratios_section.find(
                    lambda tag: tag.name == "li" and "Return on equity" in tag.get_text()
                )
                roce_li = ratios_section.find(
                    lambda tag: tag.name == "li" and "ROCE" in tag.get_text()
                )
                if roe_li:
                    vals = roe_li.find_all("span", class_="number")
                    if vals:
                        data.roe = [{"period": "Latest", "value": _safe_float(
                            vals[-1].text.replace("%", "").strip()
                        )}]
                if roce_li:
                    vals = roce_li.find_all("span", class_="number")
                    if vals:
                        data.roce = [{"period": "Latest", "value": _safe_float(
                            vals[-1].text.replace("%", "").strip()
                        )}]

            return data

        except Exception as e:
            logger.error(f"Screener.in scraping error for {ticker}: {e}")
            return FinancialData(ticker=ticker, error=str(e), source="screener.in")


class CompositeFinancialProvider(BaseFinancialProvider):
    """
    Combines yfinance and Screener.in.
    yfinance is primary; Screener enriches with ROCE and other Indian metrics.
    """

    def __init__(self):
        self._yf = YFinanceFinancialProvider()
        self._screener = ScreenerFinancialProvider()

    def is_available(self) -> bool:
        return self._yf.is_available()

    def get_financials(self, ticker: str, period: str = "annual") -> FinancialData:
        data = self._yf.get_financials(ticker, period)

        # Enrich with Screener.in where yfinance is missing ROCE
        if data.roce is None:
            screener_data = self._screener.get_financials(ticker, period)
            if screener_data.roce:
                data.roce = screener_data.roce
                logger.debug(f"ROCE enriched from Screener.in for {ticker}")
            if screener_data.roe and data.roe is None:
                data.roe = screener_data.roe

        return data
