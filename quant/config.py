from dataclasses import dataclass
from math import isfinite

SEED = 42
HORIZONS = (1, 5, 10)
MODELS = ("majority", "direction", "logistic", "forest", "boosting", "xgboost", "svm")


@dataclass(frozen=True)
class Experiment:
    horizon: int = 1
    model: str = "logistic"
    rolling_window: int | None = None

    def __post_init__(self):
        if self.horizon not in HORIZONS or self.model not in MODELS:
            raise ValueError("Unsupported horizon or model")
        if self.rolling_window is not None and (
            not isinstance(self.rolling_window, int) or self.rolling_window < 100
        ):
            raise ValueError("Rolling window must be at least 100 sessions")


@dataclass(frozen=True)
class Simulation:
    capital: float = 10_000
    cost_bps: float = 10
    slippage_bps: float = 5
    entry: float = 0.55
    delay: int = 1
    allocation: float = 1.0

    def __post_init__(self):
        if not (isfinite(self.capital) and self.capital > 0
                and 0 <= self.cost_bps + self.slippage_bps < 10_000
                and min(self.cost_bps, self.slippage_bps) >= 0
                and .5 <= self.entry <= 1 and isinstance(self.delay, int) and self.delay >= 1
                and 0 < self.allocation <= 1):
            raise ValueError("Invalid simulation settings")

