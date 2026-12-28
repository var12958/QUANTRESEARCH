"""
Abstract base class for all data providers.
Any real or mock provider must implement this interface.
Enables easy swapping of data sources without changing agent code.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional
from datetime import datetime


@dataclass
class CompanyInfo:
    """Structured company identification result."""
    company_name: str
    nse_ticker: str
    bse_code: Optional[str] = None
    sector: Optional[str] = None
    industry: Optional[str] = None
    description: Optional[str] = None
    confidence: float = 1.0
    alternatives: list = field(default_factory=list)
    source: str = "unknown"

    def is_confirmed(self) -> bool:
        return self.confidence >= 0.75

    def to_dict(self) -> dict:
        return {
            "company_name": self.company_name,
            "nse_ticker": self.nse_ticker,
            "bse_code": self.bse_code,
            "sector": self.sector,
            "industry": self.industry,
            "description": self.description,
            "confidence": self.confidence,
            "alternatives": self.alternatives,
        }


@dataclass
class PriceData:
    """Current and historical price data."""
    ticker: str
    current_price: Optional[float] = None
    currency: str = "INR"
    open_price: Optional[float] = None
    high_52w: Optional[float] = None
    low_52w: Optional[float] = None
    volume: Optional[int] = None
    market_cap: Optional[float] = None
    market_cap_str: Optional[str] = None
    pe_ratio: Optional[float] = None
    pb_ratio: Optional[float] = None
    dividend_yield: Optional[float] = None
    beta: Optional[float] = None
    price_history: Optional[Any] = None   # pandas DataFrame
    ma_50: Optional[float] = None
    ma_200: Optional[float] = None
    rsi: Optional[float] = None
    retrieved_at: str = field(default_factory=lambda: datetime.now().isoformat())
    source: str = "unknown"
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "ticker": self.ticker,
            "current_price": self.current_price,
            "currency": self.currency,
            "open_price": self.open_price,
            "high_52w": self.high_52w,
            "low_52w": self.low_52w,
            "volume": self.volume,
            "market_cap": self.market_cap,
            "market_cap_str": self.market_cap_str,
            "pe_ratio": self.pe_ratio,
            "pb_ratio": self.pb_ratio,
            "dividend_yield": self.dividend_yield,
            "beta": self.beta,
            "ma_50": self.ma_50,
            "ma_200": self.ma_200,
            "rsi": self.rsi,
            "retrieved_at": self.retrieved_at,
            "source": self.source,
            "error": self.error,
        }


@dataclass
class FinancialData:
    """Comprehensive financial data for a company."""
    ticker: str
    # Income Statement
    revenue: Optional[list] = None           # list of (period, value) tuples
    net_profit: Optional[list] = None
    ebitda: Optional[list] = None
    ebit: Optional[list] = None
    eps: Optional[list] = None
    gross_profit: Optional[list] = None
    # Margins
    net_margin: Optional[list] = None
    operating_margin: Optional[list] = None
    ebitda_margin: Optional[list] = None
    # Balance Sheet
    total_assets: Optional[list] = None
    total_debt: Optional[list] = None
    total_equity: Optional[list] = None
    cash: Optional[list] = None
    # Ratios
    roe: Optional[list] = None
    roce: Optional[list] = None
    debt_to_equity: Optional[list] = None
    current_ratio: Optional[float] = None
    # Cash Flow
    operating_cash_flow: Optional[list] = None
    investing_cash_flow: Optional[list] = None
    financing_cash_flow: Optional[list] = None
    free_cash_flow: Optional[list] = None
    # Raw DataFrames (optional)
    income_stmt_df: Optional[Any] = None
    balance_sheet_df: Optional[Any] = None
    cashflow_df: Optional[Any] = None
    # Meta
    currency: str = "INR"
    period_type: str = "annual"   # "annual" | "quarterly"
    retrieved_at: str = field(default_factory=lambda: datetime.now().isoformat())
    source: str = "unknown"
    error: Optional[str] = None


@dataclass
class NewsArticle:
    """A single news article."""
    headline: str
    summary: str = ""
    url: str = ""
    source: str = ""
    published_date: str = ""
    retrieved_at: str = field(default_factory=lambda: datetime.now().isoformat())
    sentiment: Optional[str] = None       # Positive | Neutral | Negative
    importance: Optional[str] = None      # Material | Moderately Relevant | Low Relevance

    def to_dict(self) -> dict:
        return {
            "headline": self.headline,
            "summary": self.summary,
            "url": self.url,
            "source": self.source,
            "published_date": self.published_date,
            "sentiment": self.sentiment,
            "importance": self.importance,
        }


class BaseMarketProvider(ABC):
    """Abstract interface for market/price data providers."""

    @abstractmethod
    def get_price_data(self, ticker: str) -> PriceData:
        """Fetch current and historical price data."""
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Check if this provider is currently reachable."""
        ...


class BaseFinancialProvider(ABC):
    """Abstract interface for financial statement data providers."""

    @abstractmethod
    def get_financials(self, ticker: str, period: str = "annual") -> FinancialData:
        """Fetch financial statements."""
        ...

    @abstractmethod
    def is_available(self) -> bool:
        ...


class BaseNewsProvider(ABC):
    """Abstract interface for news/search providers."""

    @abstractmethod
    def search_news(self, query: str, days: int = 2) -> list[NewsArticle]:
        """Search for recent news articles."""
        ...

    @abstractmethod
    def is_available(self) -> bool:
        ...


class BaseWebResearchProvider(ABC):
    """Abstract interface for general web research."""

    @abstractmethod
    def search(self, query: str, max_results: int = 5) -> list[dict]:
        """Perform a web search and return structured results."""
        ...

    @abstractmethod
    def is_available(self) -> bool:
        ...
