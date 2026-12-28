"""Exploratory diagnostics and paired moving-block inference."""
from inspect import signature

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import adfuller

from quant.config import SEED


def diagnostics(series: pd.Series) -> dict:
    series = series.dropna()
    options = {"result_object": False} if "result_object" in signature(adfuller).parameters else {}
    test = adfuller(series, autolag="AIC", **options)
    return {"describe": series.describe().to_dict(), "adf_statistic": test[0], "adf_p": test[1],
            "autocorrelation": {lag: series.autocorr(lag) for lag in (1, 5, 10, 20)}}


def paired_blocks(difference, block: int, repetitions: int = 4999) -> dict:
    values = np.asarray(difference, dtype=float)
    n = len(values)
    if not 1 <= block <= n:
        raise ValueError("Block length must be within the sample")
    generator = np.random.default_rng(SEED)
    starts = generator.integers(0, n-block+1, (repetitions, int(np.ceil(n/block))))
    indices = (starts[..., None] + np.arange(block)).reshape(repetitions, -1)[:, :n]
    means = values[indices].mean(axis=1)
    observed = values.mean()
    return {"difference": observed, "ci95": np.quantile(means, [.025, .975]).tolist(),
            "p": (1 + (abs(means - means.mean()) >= abs(observed)).sum()) / (repetitions + 1),
            "block": block}


def holm(results: list[dict]) -> None:
    if results:
        adjusted = multipletests([result["p"] for result in results], method="holm")[1]
        for result, p in zip(results, adjusted):
            result["holm_p"] = p

