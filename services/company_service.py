"""
Company identification service.
Wraps the LLM-based company identification with additional validation.
"""

from __future__ import annotations
import json
import re
from typing import Optional

from loguru import logger

import config
from data.base_provider import CompanyInfo
from utils.cache import cached

# LLM setup
try:
    from langchain_google_genai import ChatGoogleGenerativeAI
    _GEMINI_AVAILABLE = bool(config.GOOGLE_API_KEY)
except ImportError:
    _GEMINI_AVAILABLE = False
    logger.warning("langchain-google-genai not installed.")

# Common Indian stock ticker corrections
_TICKER_CORRECTIONS = {
    "BAJAJFINANCE": "BAJFINANCE",
    "BAJAJFINSV": "BAJAJFINSV",
    "HDFC BANK": "HDFCBANK",
    "ICICI BANK": "ICICIBANK",
    "KOTAK BANK": "KOTAKBANK",
    "AXIS BANK": "AXISBANK",
    "SBI": "SBIN",
    "STATE BANK": "SBIN",
    "WIPRO LTD": "WIPRO",
    "INFOSYS": "INFY",
    "TCS": "TCS",
    "HINDUSTAN UNILEVER": "HINDUNILVR",
    "HUL": "HINDUNILVR",
    "MARUTI": "MARUTI",
    "MARUTI SUZUKI": "MARUTI",
    "ADANI PORTS": "ADANIPORTS",
    "ADANI ENTERPRISES": "ADANIENT",
    "TECH MAHINDRA": "TECHM",
    "L&T": "LT",
    "LARSEN": "LT",
    "NTPC LTD": "NTPC",
    "POWER GRID": "POWERGRID",
    "ONGC": "ONGC",
    "COAL INDIA": "COALINDIA",
    "BHARTI AIRTEL": "BHARTIARTL",
    "AIRTEL": "BHARTIARTL",
    "NESTLE": "NESTLEIND",
    "DR REDDY": "DRREDDY",
    "CIPLA LTD": "CIPLA",
    "SUN PHARMA": "SUNPHARMA",
    "ASIAN PAINTS": "ASIANPAINT",
    "TITAN": "TITAN",
    "ULTRACEMCO": "ULTRACEMCO",
    "ULTRATECH": "ULTRACEMCO",
    "BAJAJ AUTO": "BAJAJ-AUTO",
    "HERO MOTOCORP": "HEROMOTOCO",
    "EICHER MOTORS": "EICHERMOT",
    "M&M": "M&M",
    "MAHINDRA": "M&M",
    "JSW STEEL": "JSWSTEEL",
    "TATA STEEL": "TATASTEEL",
    "GRASIM": "GRASIM",
    "INDUSIND BANK": "INDUSINDBK",
    "BRITANNIA": "BRITANNIA",
    "DABUR": "DABUR",
    "GODREJ": "GODREJCP",
    "ITC LTD": "ITC",
}


def _normalize_input(user_input: str) -> str:
    """Normalize user input for matching."""
    return user_input.strip().upper().replace(".", "").replace(",", "")


def _check_known_ticker(user_input: str) -> Optional[str]:
    """Check if user input matches a known ticker correction."""
    normalized = _normalize_input(user_input)
    return _TICKER_CORRECTIONS.get(normalized)


def _extract_json(text: str) -> Optional[dict]:
    """Extract JSON from LLM response (handles markdown code blocks)."""
    # Try to extract from ```json ... ```
    match = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", text)
    if match:
        text = match.group(1)
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        # Try to find JSON object
        match = re.search(r"\{[\s\S]+\}", text)
        if match:
            try:
                return json.loads(match.group(0))
            except Exception:
                return None
    return None


class CompanyService:
    """
    Identifies Indian companies from user input using LLM + rule-based matching.
    """

    def __init__(self):
        self._llm = None
        if _GEMINI_AVAILABLE:
            try:
                self._llm = ChatGoogleGenerativeAI(
                    model=config.GEMINI_MODEL,
                    google_api_key=config.GOOGLE_API_KEY,
                    temperature=0.0,
                )
                logger.info(f"LLM initialized: {config.GEMINI_MODEL}")
            except Exception as e:
                logger.error(f"Failed to initialize LLM: {e}")

    def identify_company(self, user_input: str) -> CompanyInfo:
        """
        Identify an Indian company from user input.
        Returns a CompanyInfo object.
        """
        if not user_input or not user_input.strip():
            return CompanyInfo(
                company_name="Unknown",
                nse_ticker="UNKNOWN",
                confidence=0.0,
                description="Empty input provided.",
            )

        user_input = user_input.strip()
        logger.info(f"Identifying company: '{user_input}'")

        # Check known ticker corrections first (no LLM needed)
        corrected = _check_known_ticker(user_input)
        if corrected:
            logger.debug(f"Known ticker match: {user_input} → {corrected}")

        # Use LLM for identification
        if self._llm:
            return self._llm_identify(user_input)
        else:
            # Fallback: treat input as ticker directly
            logger.warning("LLM unavailable — using input as ticker directly")
            ticker = _normalize_input(user_input)
            return CompanyInfo(
                company_name=user_input.title(),
                nse_ticker=ticker,
                confidence=0.5,
                description="LLM unavailable. Treating input as NSE ticker.",
                source="fallback",
            )

    @cached(ttl=config.CACHE_TTL_COMPANY, key_prefix="company_id")
    def _llm_identify(self, user_input: str) -> CompanyInfo:
        """Use LLM to identify the company."""
        from utils.prompts import COMPANY_IDENTIFICATION_PROMPT

        prompt = COMPANY_IDENTIFICATION_PROMPT.format(user_input=user_input)

        try:
            response = self._llm.invoke(prompt)
            content = response.content if hasattr(response, "content") else str(response)
            logger.debug(f"LLM company ID response: {content[:300]}")

            data = _extract_json(content)
            if not data:
                logger.error(f"Could not parse LLM response as JSON: {content[:200]}")
                return CompanyInfo(
                    company_name=user_input,
                    nse_ticker=_normalize_input(user_input),
                    confidence=0.3,
                    description="Could not parse company information. Please verify the ticker.",
                    source="llm_parse_error",
                )

            return CompanyInfo(
                company_name=data.get("company_name", user_input),
                nse_ticker=data.get("nse_ticker", "").upper().strip(),
                bse_code=data.get("bse_code"),
                sector=data.get("sector"),
                industry=data.get("industry"),
                description=data.get("description", ""),
                confidence=float(data.get("confidence", 0.5)),
                alternatives=data.get("alternatives", []),
                source="gemini_llm",
            )

        except Exception as e:
            logger.error(f"LLM company identification error: {e}")
            return CompanyInfo(
                company_name=user_input,
                nse_ticker=_normalize_input(user_input),
                confidence=0.3,
                description=f"Error during identification: {str(e)[:100]}",
                source="error",
            )

    def validate_ticker_with_market(self, company_info: CompanyInfo) -> CompanyInfo:
        """
        Validate the identified ticker against yfinance market data.
        Updates confidence based on whether the ticker actually returns data.
        """
        from data.market_provider import YFinanceMarketProvider
        provider = YFinanceMarketProvider()
        price_data = provider.get_price_data(company_info.nse_ticker)

        if price_data.error or price_data.current_price is None:
            logger.warning(
                f"Ticker {company_info.nse_ticker} not validated in market data. "
                f"Error: {price_data.error}"
            )
            company_info.confidence = max(0.3, company_info.confidence - 0.2)
        else:
            logger.info(
                f"Ticker {company_info.nse_ticker} validated. "
                f"Price: ₹{price_data.current_price}"
            )
            company_info.confidence = min(1.0, company_info.confidence + 0.1)

        return company_info
