"""Daily exchange-local bars with source provenance and refreshable snapshots."""
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from io import StringIO
import json
import re

import numpy as np
import pandas as pd
import yfinance as yf
from loguru import logger

from utils.cache import get_cache

COLUMNS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]


@dataclass
class History:
    bars: pd.DataFrame
    source: dict


def validate_bars(raw: pd.DataFrame) -> pd.DataFrame:
    if raw.empty or not set(COLUMNS).issubset(raw):
        raise ValueError("Complete OHLCV and adjusted close are unavailable")
    bars = raw.reindex(columns=[*COLUMNS, "Dividends", "Stock Splits"]).apply(
        pd.to_numeric, errors="coerce"
    )
    bars.index = pd.DatetimeIndex(pd.to_datetime(bars.index)).tz_localize(None).normalize()
    bars = bars.loc[~bars.index.duplicated(keep="last")].sort_index()
    bars = bars.loc[~bars.index.isna()]
    prices = bars[COLUMNS[:-1]]
    valid = (
        np.isfinite(bars[COLUMNS]).all(axis=1) & prices.gt(0).all(axis=1)
        & bars.Volume.ge(0) & bars.High.ge(bars[["Open", "Close", "Low"]].max(axis=1))
        & bars.Low.le(bars[["Open", "Close"]].min(axis=1))
    )
    if not valid.all():
        raise ValueError(f"{(~valid).sum()} invalid sessions; row deletion would distort trading horizons")
    if bars.empty:
        raise ValueError("No valid completed sessions")
    return bars


def load_history(ticker: str, start: str, end: str) -> History:
    ticker = ticker.strip().upper()
    if not re.fullmatch(r"[A-Z0-9^][A-Z0-9.^=\-]{0,29}", ticker):
        raise ValueError("Enter a Yahoo Finance ticker such as AAPL or TCS.NS")
    start_date, end_date = pd.Timestamp(start).date(), pd.Timestamp(end).date()
    end_date = min(end_date, datetime.now(timezone.utc).date())
    if start_date >= end_date:
        raise ValueError("Start must precede the exclusive history end date")
    key = f"quant-bars-v1:{ticker}:{start_date}:{end_date}"
    cache = get_cache()
    cached = cache.get(key)
    if cached is not None:
        return cached
    try:
        raw = yf.Ticker(ticker).history(
            start=str(start_date), end=str(end_date), auto_adjust=False, actions=True,
            timeout=15, raise_errors=True,
        )
        bars = validate_bars(raw)
    except Exception as exc:
        logger.warning("History retrieval failed for {}: {}", ticker, exc)
        raise ValueError(f"Yahoo Finance history unavailable for {ticker} ({type(exc).__name__})") from exc
    url = f"https://finance.yahoo.com/quote/{ticker}/history/"
    snapshot = History(bars, {
        "provider": "Yahoo Finance via yfinance", "url": url, "ticker": ticker,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "sha256": hashlib.sha256(bars.to_csv().encode()).hexdigest(),
        "start": str(start_date), "end_exclusive": str(end_date),
    })
    cache.set(key, snapshot, ttl=86_400)
    return snapshot


def save_snapshot(history: History, path) -> None:
    path.write_text(json.dumps({"source": history.source, "csv": history.bars.to_csv()}),
                    encoding="utf-8")


def read_snapshot(path) -> History:
    snapshot = json.loads(path.read_text(encoding="utf-8"))
    if hashlib.sha256(snapshot["csv"].encode()).hexdigest() != snapshot["source"]["sha256"]:
        raise ValueError("Snapshot checksum mismatch")
    bars = pd.read_csv(StringIO(snapshot["csv"]), index_col=0, float_precision="round_trip")
    return History(validate_bars(bars), snapshot["source"])


def archive_histories(path, tickers: list[str], start: str, end: str, source_url: str) -> dict:
    """Load a research archive with the sp500-data release schema."""
    raw = pd.read_parquet(path, filters=[
        ("ticker", "in", tickers), ("date", ">=", pd.Timestamp(start)), ("date", "<", pd.Timestamp(end)),
    ])
    raw["date"] = pd.to_datetime(raw["date"]).dt.tz_localize(None)
    available = raw.loc[raw.date.ge(start) & raw.date.lt(end)]
    histories = {}
    column_map = {"open": "Open", "high": "High", "low": "Low", "close": "Close",
                  "volume": "Volume", "adj_close": "Adj Close", "dividends": "Dividends",
                  "stock_splits": "Stock Splits"}
    for ticker, sample in available.groupby("ticker"):
        providers = sample["source"].unique()
        if len(providers) != 1:
            raise ValueError(f"{ticker} spans upstream sources with different adjustment conventions")
        bars = validate_bars(sample.set_index("date").rename(columns=column_map))
        histories[ticker] = History(bars, {
            "provider": f"sp500-data archive ({providers[0]})", "ticker": ticker, "url": source_url,
            "retrieved_at": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
            "sha256": hashlib.sha256(bars.to_csv().encode()).hexdigest(),
            "start": start, "end_exclusive": end,
        })
    return histories


def align_published(sessions: pd.DatetimeIndex, records: pd.DataFrame,
                    exchange_timezone: str = "America/New_York") -> pd.DataFrame:
    """Join UTC publication timestamps to the next local session at the earliest.

    Date-only or timezone-naive release data cannot establish availability.
    Using the next session also handles after-close releases and early closes.
    """
    published = records["published_at"].map(pd.Timestamp)
    if published.isna().any() or any(value.tzinfo is None for value in published):
        raise ValueError("Publication timestamps must include a timezone")
    local_dates = pd.to_datetime(published, utc=True).dt.tz_convert(exchange_timezone)
    right = records.copy()
    right["publication_date"] = local_dates.dt.tz_localize(None).dt.normalize()
    right["published_at"] = pd.to_datetime(published, utc=True)
    right = right.sort_values(["publication_date", "published_at"])
    left = pd.DataFrame({"session": sessions}).sort_values("session")
    return pd.merge_asof(left, right, left_on="session", right_on="publication_date",
                         allow_exact_matches=False).set_index("session")

