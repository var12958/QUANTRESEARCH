"""
Central configuration for AI Multi-Agent Stock Researcher.
All weights, thresholds, and settings are defined here — never hard-coded.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ─────────────────────────────────────────────
# APPLICATION
# ─────────────────────────────────────────────
APP_NAME = "AI Multi-Agent Stock Researcher"
APP_VERSION = "2.0.0"
APP_ENV = os.getenv("APP_ENV", "development")
USE_MOCK_DATA = os.getenv("USE_MOCK_DATA", "false").lower() == "true"

# ─────────────────────────────────────────────
# LLM
# ─────────────────────────────────────────────
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_TEMPERATURE = float(os.getenv("GEMINI_TEMPERATURE", "0.1"))
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "4096"))

# ─────────────────────────────────────────────
# SEARCH / NEWS
# ─────────────────────────────────────────────
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
NEWS_API_KEY = os.getenv("NEWS_API_KEY", "")
SERPAPI_KEY = os.getenv("SERPAPI_KEY", "")

# ─────────────────────────────────────────────
# DATABASE
# ─────────────────────────────────────────────
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./research.db")

# ─────────────────────────────────────────────
# CACHE TTL (seconds)
# ─────────────────────────────────────────────
CACHE_TTL_FINANCIAL = int(os.getenv("CACHE_TTL_FINANCIAL", "3600"))   # 1 hour
CACHE_TTL_NEWS = int(os.getenv("CACHE_TTL_NEWS", "300"))              # 5 min
CACHE_TTL_COMPANY = int(os.getenv("CACHE_TTL_COMPANY", "86400"))      # 24 hr
CACHE_DIR = os.getenv("CACHE_DIR", "./.disk_cache")

# ─────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# ─────────────────────────────────────────────
# HYBRID SCORING WEIGHTS
# All weights must sum to 1.0
# To change weights, edit ONLY this dictionary.
# ─────────────────────────────────────────────
SCORING_WEIGHTS = {
    "fundamental":    0.30,  # Business quality, revenue/profit growth, margins
    "financial":      0.25,  # Balance sheet, cash flow, debt
    "risk":           0.15,  # Risk-adjusted (10 = low risk, 0 = very high risk)
    "management":     0.10,  # Management quality, commentary, governance
    "valuation":      0.10,  # P/E, P/B, EV/EBITDA vs history
    "technical":      0.05,  # Price trend, MA, RSI (supporting, not dominant)
    "news":           0.05,  # Recent news sentiment
}

assert abs(sum(SCORING_WEIGHTS.values()) - 1.0) < 1e-9, (
    "SCORING_WEIGHTS must sum to 1.0"
)

# Max adjustment Lead Agent can make to base score (±)
LEAD_AGENT_MAX_ADJUSTMENT = 0.5

# ─────────────────────────────────────────────
# SCORE INTERPRETATION BANDS
# ─────────────────────────────────────────────
SCORE_BANDS = [
    (9.0, 10.0, "Exceptional",           "🟢"),
    (8.0,  9.0, "Very Strong",           "🟢"),
    (7.0,  8.0, "Strong",                "🟢"),
    (6.0,  7.0, "Moderately Positive",   "🟡"),
    (5.0,  6.0, "Neutral",               "🟡"),
    (4.0,  5.0, "Weak",                  "🔴"),
    (0.0,  4.0, "High Concern",          "🔴"),
]

def get_score_band(score: float) -> dict:
    """Return the label and emoji for a given score.

    Uses half-open intervals [low, high) for all bands except the last,
    which uses [low, high] to capture the maximum value of 10.
    This prevents boundary values (e.g. 6.0, 7.0) from matching two bands.
    """
    bands = list(SCORE_BANDS)
    for i, (low, high, label, emoji) in enumerate(bands):
        is_last = (i == len(bands) - 1)
        if is_last:
            if low <= score <= high:
                return {"label": label, "emoji": emoji, "low": low, "high": high}
        else:
            if low <= score < high:
                return {"label": label, "emoji": emoji, "low": low, "high": high}
    return {"label": "Unknown", "emoji": "⚪", "low": 0, "high": 10}

# ─────────────────────────────────────────────
# RULE-BASED FLAG THRESHOLDS (configurable)
# ─────────────────────────────────────────────
FLAG_THRESHOLDS = {
    # Revenue growth
    "revenue_growth_strong_pct":    15.0,   # ≥ this → green flag
    "revenue_growth_weak_pct":       0.0,   # < this → red flag
    "revenue_growth_concern_pct":   -5.0,   # < this → stronger concern

    # Profit
    "profit_growth_strong_pct":     10.0,
    "profit_growth_concern_pct":    -5.0,

    # Margins
    "margin_improvement_strong_pct": 1.0,   # > 1% improvement → green
    "margin_decline_concern_pct":   -2.0,   # < -2% decline → red

    # ROE
    "roe_strong_pct":               15.0,
    "roe_concern_pct":               8.0,

    # ROCE
    "roce_strong_pct":              15.0,
    "roce_concern_pct":              8.0,

    # Debt/Equity
    "de_ratio_healthy":              0.5,
    "de_ratio_concern":              1.5,
    "de_ratio_high":                 3.0,

    # Cash flow
    "fcf_negative_concern":          0.0,   # FCF < 0 → concern

    # Valuation
    "pe_expensive_pct":             50.0,   # > 50% above hist avg → expensive
    "pe_attractive_pct":           -20.0,   # > 20% below hist avg → attractive
}

# ─────────────────────────────────────────────
# NEWS RECENCY
# ─────────────────────────────────────────────
NEWS_PRIORITY_DAYS = 2          # Prioritize news from last N days
NEWS_MAX_ARTICLES = 15          # Maximum articles to analyse
NEWS_SEARCH_QUERIES_MAX = 5     # Max Tavily queries per research run

# ─────────────────────────────────────────────
# RAG SETTINGS
# ─────────────────────────────────────────────
RAG_CHUNK_SIZE = 800
RAG_CHUNK_OVERLAP = 100
RAG_TOP_K = 5
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # HuggingFace sentence-transformers
VECTOR_STORE_PATH = "./faiss_index"

# ─────────────────────────────────────────────
# MARKET / EXCHANGE CONFIG
# ─────────────────────────────────────────────
DEFAULT_EXCHANGE = "NSE"
SUPPORTED_EXCHANGES = ["NSE", "BSE"]
INDIAN_MARKET_TIMEZONE = "Asia/Kolkata"
YFINANCE_NS_SUFFIX = ".NS"     # NSE ticker suffix for yfinance
YFINANCE_BO_SUFFIX = ".BO"     # BSE ticker suffix for yfinance

# ─────────────────────────────────────────────
# DISCLAIMER
# ─────────────────────────────────────────────
DISCLAIMER = (
    "⚠️ **Disclaimer**: This tool provides AI-assisted research and a second opinion "
    "based on available data. It is **not financial advice** and does **not** guarantee "
    "investment returns. Users should independently verify information and make their "
    "own investment decisions. This application is not affiliated with SEBI, NSE, BSE, "
    "or any regulated financial entity."
)
