"""Reproducible model comparison and independent strategy simulation."""
from dataclasses import asdict, replace
import time

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import precision_recall_curve, roc_curve

from quant.backtest import signals, simulate
from quant.config import Experiment, Simulation, MODELS, SEED
from quant.data import History
from quant.features import make_features, target
from quant.models import fit, scores
from quant.statistics import diagnostics, holm, paired_blocks

ABLATIONS = {
    "price": ("price",),
    "technical": ("price", "technical"),
    "statistical": ("price", "technical", "risk", "benchmark"),
}


def analyze(history: History, experiment: Experiment, simulation: Simulation,
            benchmark: History | None = None, *, full: bool = True) -> dict:
    started = time.perf_counter()
    bars = history.bars
    features = make_features(bars, benchmark.bars["Adj Close"] if benchmark else None)
    features = features.iloc[40:]
    h = experiment.horizon
    labels = target(bars["Adj Close"], h).reindex(features.index).dropna().astype(int)
    cutoff = int(.8 * len(labels))
    if cutoff - h < 240 or len(labels) - cutoff < 60:
        raise ValueError("Select at least 350–400 daily sessions for purged validation and testing")
    train = labels.iloc[:cutoff-h]
    test = labels.iloc[cutoff:]
    x_train, x_test = features.loc[train.index], features.loc[test.index]
    models, predictions, rows, failures = {}, {}, {}, {}
    for name in (MODELS if full else dict.fromkeys(("majority", "direction", "logistic", experiment.model))):
        try:
            model = fit(x_train, train, replace(experiment, model=name))
            p = model.probability(x_test)
            rows[name] = scores(test, p, model.direction(x_test) if name == "direction" else None)
            rows[name]["train_accuracy"] = scores(
                train, model.probability(x_train), model.direction(x_train) if name == "direction" else None
            )["accuracy"]
            if name not in ("direction", "svm"):
                raw = model.probability(x_test, calibrated=False)
                rows[name]["uncalibrated_brier"] = scores(test, raw)["brier"]
            rows[name]["candidate"] = model.candidate
            predictions[name], models[name] = p, model
        except (ValueError, ImportError) as exc:
            if name in ("majority", "logistic", experiment.model):
                raise
            failures[name] = str(exc)
    selected = models[experiment.model]
    p = predictions[experiment.model]
    ablations, comparisons = {}, []
    full_logistic = predictions["logistic"]
    for group, enabled in ABLATIONS.items() if full else ():
        columns = [column for column in features if column.split("_", 1)[0] in enabled]
        reduced = fit(x_train[columns], train, replace(experiment, model="logistic"))
        reduced_p = reduced.probability(x_test)
        ablations[group] = scores(test, reduced_p)
        if group != "price":
            comparisons.append({"comparison": f"{group} vs {previous_group}", **paired_blocks(
                (test - previous_p)**2 - (test - reduced_p)**2, max(10, 2*h)
            )})
        previous_group, previous_p = group, reduced_p
    if full:
        comparisons.append({"comparison": "All features vs statistical", **paired_blocks(
            (test - previous_p)**2 - (test - full_logistic)**2, max(10, 2*h)
        )})
    for name, proba in predictions.items():
        if name not in ("majority", "direction"):
            comparisons.append({"comparison": f"{name} vs majority", **paired_blocks(
                (test - predictions["majority"])**2 - (test - proba)**2, max(10, 2*h)
            )})
    holm(comparisons)
    importance = pd.Series(dtype=float)
    if selected.estimator is not None and experiment.model != "majority":
        # Evaluate the validated estimator with its actual calibrated predictions.
        result = permutation_importance(
            selected.estimator, x_test, test,
            scoring=lambda _, x, y: -np.mean((selected.probability(x)-y)**2),
            n_repeats=5, random_state=SEED,
        )
        importance = pd.Series(result.importances_mean, index=x_test.columns).sort_values(ascending=False)
    risk = features["risk_volatility"]
    high = risk.loc[test.index] > risk.loc[train.index].median()
    directions = selected.direction(x_test)
    regimes = {name: scores(test.loc[mask], p[mask.to_numpy()], directions[mask.to_numpy()]) for name, mask in
               (("high", high), ("low", ~high)) if mask.any()}
    drift = {str(year): scores(test.loc[mask], p[mask], directions[mask]) for year in test.index.year.unique()
             if (mask := test.index.year == year).sum() >= 20}

    # Leave the trailing unlabeled period out of strategy evaluation as well.
    evaluation_bars = bars.loc[test.index[0]:test.index[-1]]
    close = bars["Adj Close"]
    fixed = {
        "Model": signals(pd.Series(p, index=test.index), simulation.entry),
        "Logistic": signals(pd.Series(full_logistic, index=test.index), simulation.entry),
        "Buy and hold": pd.Series(1., index=test.index),
        "20/50 SMA": close.rolling(20).mean().gt(close.rolling(50).mean()).astype(float),
        "Cash": pd.Series(index=pd.DatetimeIndex([]), dtype=float),
    }
    for name in ("forest", "boosting", "xgboost", "svm"):
        if name in predictions and name != experiment.model:
            fixed[name] = signals(pd.Series(predictions[name], index=test.index), simulation.entry)
    gross = replace(simulation, cost_bps=0, slippage_bps=0)
    benchmark_name = "Market / sector benchmark"
    assets = dict.fromkeys(fixed, evaluation_bars)
    if benchmark is not None:
        peer = benchmark.bars.reindex(evaluation_bars.index)
        if peer["Adj Close"].notna().all():
            fixed[benchmark_name] = pd.Series(1., index=test.index)
            assets[benchmark_name] = peer
    backtests = {name: simulate(assets[name], signal.where(signal.index >= test.index[0]), simulation)
                 for name, signal in fixed.items()}
    for name, result in backtests.items():
        result.metrics["gross_return"] = simulate(
            assets[name], fixed[name].loc[test.index[0]:], gross
        ).metrics["total_return"]
        result.metrics["excess_vs_buy_hold"] = (
            result.metrics["total_return"] - backtests["Buy and hold"].metrics["total_return"]
        )
    reliability = pd.DataFrame()
    curves = {}
    if test.nunique() == 2:
        observed, estimated = calibration_curve(test, p, n_bins=8, strategy="quantile")
        reliability = pd.DataFrame({"estimated": estimated, "observed": observed})
        fpr, tpr, _ = roc_curve(test, p)
        precision, recall, _ = precision_recall_curve(test, p)
        curves = {"ROC": pd.Series(tpr, index=fpr), "Precision–recall": pd.Series(precision, index=recall)}
    probability = float(selected.probability(features.iloc[[-1]])[0])
    block_accuracy = paired_blocks((directions == test).astype(float), max(10, 2*h))
    baseline = rows["majority"]
    warning = rows[experiment.model]["brier"] >= baseline["brier"]
    limitations = [
        "Prices are retrospective provider-adjusted data and the universe is manually selected.",
        "Historical timestamped filings and archival news were unavailable to this model.",
        "Holdout calibration measures population-level reliability. A single forecast has no validated confidence interval.",
        "Strategy execution uses adjusted open proxies, fixed slippage and fractional units.",
        "The forecast uses the frozen pre-holdout fit. Model drift may weaken recent forecasts.",
        "The direction heuristic uses today's sign and separately estimates P(up) by sign." if
        experiment.model == "direction" else "The model classifies direction at estimated P(up) above 50%.",
    ]
    if warning:
        limitations.append("Holdout Brier loss did not beat the majority prior.")
    logger.info("Quant research finished for {} horizon={} model={} samples={}", history.source["ticker"],
                h, experiment.model, len(test))
    return {
        "status": "completed", "source": history.source,
        "benchmark_source": benchmark.source if benchmark else None,
        "forecast": {"as_of": features.index[-1].date().isoformat(), "horizon": h,
                     "up_probability": probability, "direction": "up" if selected.direction(features.iloc[[-1]])[0] else "flat/down",
                     "model": experiment.model, "test_start": test.index[0].date().isoformat(),
                     "train_last_label_date": bars.index[bars.index.get_loc(train.index[-1])+h].date().isoformat(),
                     "test_end": test.index[-1].date().isoformat(),
                     "accuracy_block_ci": block_accuracy["ci95"], "weak_baseline_comparison": warning,
                     "limitations": limitations},
        "models": rows, "model_errors": failures, "comparisons": comparisons,
        "ablation": ablations, "importance": importance, "backtests": backtests, "regimes": regimes,
        "drift": drift, "curves": curves, "reliability": reliability, "test_probability": pd.Series(p, index=test.index),
        "test_labels": test, "test_direction": directions,
        "bars": bars, "features": features, "fitted_models": models,
        "simulation": asdict(simulation),
        "diagnostics": diagnostics(features["price_return"]),
        "correlation": {method: x_train.corr(method=method) for method in ("pearson", "spearman")},
        "elapsed_seconds": round(time.perf_counter()-started, 3),
    }

