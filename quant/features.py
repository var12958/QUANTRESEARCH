"""Close-observable features, adjusted prices and session-based labels."""
import numpy as np
import pandas as pd

GROUPS = ("price", "technical", "risk", "volume", "benchmark")


def make_features(bars: pd.DataFrame, benchmark: pd.Series | None = None) -> pd.DataFrame:
    close = bars["Adj Close"]
    adjustment = close / bars.Close
    high, low = bars.High * adjustment, bars.Low * adjustment
    ret = close.pct_change()
    log_ret = np.log(close).diff()
    mean, std = ret.rolling(20).mean(), ret.rolling(20).std()
    sma = close.rolling(20).mean()
    dispersion = close.rolling(20).std()
    ema = close.ewm(span=20, adjust=False, min_periods=20).mean()
    gains = close.diff().clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    losses = (-close.diff().clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    macd = (close.ewm(span=12, adjust=False, min_periods=12).mean()
            - close.ewm(span=26, adjust=False, min_periods=26).mean())
    true_range = pd.concat([high-low, (high-close.shift()).abs(), (low-close.shift()).abs()],
                           axis=1).max(axis=1)
    features = pd.DataFrame({
        "price_return": ret, "price_log_return": log_ret, "price_lag1": ret.shift(),
        "price_lag5": ret.shift(5), "price_cumulative_20": close.pct_change(20),
        "price_momentum_5": close.pct_change(5), "price_mean_20": mean,
        "technical_sma_relative": close / sma - 1, "technical_ema_relative": close / ema - 1,
        "technical_rsi": 100 * gains / (gains + losses),
        "technical_macd_relative": macd / close,
        "technical_macd_signal_relative": macd.ewm(span=9, adjust=False).mean() / close,
        "technical_bollinger_upper": (sma + 2 * dispersion) / close - 1,
        "technical_bollinger_lower": (sma - 2 * dispersion) / close - 1,
        "technical_atr_relative": true_range.ewm(alpha=1/14, adjust=False, min_periods=14).mean() / close,
        "risk_std": std, "risk_volatility": std * np.sqrt(252),
        "risk_skew": ret.rolling(20).skew(), "risk_kurtosis": ret.rolling(20).kurt(),
        "risk_zscore": (ret - mean) / std,
        "volume_relative": bars.Volume / bars.Volume.rolling(20).mean(),
    })
    if benchmark is not None:
        # Conservatively use only the preceding benchmark session.
        market = benchmark.pct_change().shift().reindex(close.index)
        features["benchmark_corr"] = ret.rolling(30, min_periods=20).corr(market)
        valid_market = market.where(ret.notna())
        features["benchmark_beta"] = (ret.rolling(30, min_periods=20).cov(valid_market)
                                      / valid_market.rolling(30, min_periods=20).var())
    return features.replace([np.inf, -np.inf], np.nan)


def target(close: pd.Series, horizon: int) -> pd.Series:
    future = close.shift(-horizon)
    return future.gt(close).where(future.notna()).astype("Int8").rename("up")

