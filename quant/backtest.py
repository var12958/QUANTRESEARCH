"""Single-asset, long-only simulation in adjusted price units."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant.config import Simulation


@dataclass
class Backtest:
    equity: pd.Series
    drawdown: pd.Series
    trades: pd.DataFrame
    metrics: dict


def signals(probability: pd.Series, threshold: float) -> pd.Series:
    return pd.Series(np.select([probability > threshold, probability < 1-threshold],
                               [1.0, 0.0], default=np.nan), index=probability.index)


def simulate(bars: pd.DataFrame, signal: pd.Series, settings: Simulation) -> Backtest:
    """A target of 1 enters, 0 exits, and a missing value holds."""
    if bars.empty:
        raise ValueError("Simulation requires at least one session")
    if not signal.dropna().isin([0, 1]).all():
        raise ValueError("Signals must be enter (1), exit (0), or missing (hold)")
    desired = signal.reindex(bars.index).shift(settings.delay)
    opening = bars.Open * bars["Adj Close"] / bars.Close
    cash, units, basis = float(settings.capital), 0.0, 0.0
    fee = settings.cost_bps / 10_000
    slip = settings.slippage_bps / 10_000
    values, trades = [], []
    for date, target, price, close in zip(bars.index, desired, opening, bars["Adj Close"]):
        if target == 1 and units == 0:
            fill = price * (1 + slip)
            basis = cash * settings.allocation
            units = basis / (fill * (1 + fee))
            cost = units * fill * fee
            cash -= basis
            trades.append((date, "buy", units, fill, cost, units * (fill-price), None))
        elif target == 0 and units > 0:
            fill = price * (1 - slip)
            cost = units * fill * fee
            proceeds = units * fill - cost
            cash += proceeds
            trades.append((date, "sell", units, fill, cost, units * (price-fill), proceeds-basis))
            units = 0
        values.append(cash + units * close)
    equity = pd.Series(values, index=bars.index, name="equity")
    returns = equity.div(equity.shift(fill_value=settings.capital)).sub(1)
    drawdown = equity.div(equity.cummax().clip(lower=settings.capital)).sub(1)
    trade_table = pd.DataFrame(trades, columns=["date", "side", "units", "fill", "fee", "slippage", "pnl"])
    closed = trade_table.loc[trade_table.side.eq("sell"), "pnl"].dropna()
    std = returns.std(ddof=0)
    downside = np.sqrt(np.square(returns.clip(upper=0)).mean())
    total = equity.iloc[-1] / settings.capital - 1
    return Backtest(equity, drawdown, trade_table, {
        "total_return": total, "annualized_return": (1 + total)**(252/len(equity)) - 1,
        "annualized_volatility": std * np.sqrt(252),
        "sharpe": returns.mean() / std * np.sqrt(252) if std else None,
        "sortino": returns.mean() / downside * np.sqrt(252) if downside else None,
        "max_drawdown": drawdown.min(), "win_rate": (closed > 0).mean() if len(closed) else None,
        "turnover": (trade_table.units * trade_table.fill).sum() / equity.mean(),
        "fees": trade_table.fee.sum(), "slippage": trade_table.slippage.sum(),
        "fills": len(trades),
    })

