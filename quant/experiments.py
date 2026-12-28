"""Run the fixed research panel and persist snapshots, results and fitted models."""
import argparse
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from quant.config import Experiment, HORIZONS, SEED, Simulation
from quant.data import archive_histories, load_history, read_snapshot, save_snapshot
from quant.features import make_features, target
from quant.models import fit, scores
from quant.research import analyze
from quant.statistics import holm

PANEL = {"AAPL": "XLK", "JPM": "XLF", "XOM": "XLE", "UNH": "XLV", "WMT": "XLP"}
ARCHIVE_URL = "https://github.com/Johnbrick123/sp500-data/releases/download/data/prices.parquet"


def cross_stock(histories: dict, horizons) -> list[dict]:
    panel = {ticker: histories[ticker].bars for ticker in PANEL if ticker in histories}
    if len(panel) < 2:
        return []
    cutoff = min(bars.index[int(len(bars)*.8)] for bars in panel.values())
    features = {ticker: make_features(bars).iloc[40:] for ticker, bars in panel.items()}
    rows = []
    for horizon in horizons:
        labels = {ticker: target(bars["Adj Close"], horizon).reindex(features[ticker].index)
                  for ticker, bars in panel.items()}
        for origin, origin_bars in panel.items():
            dates = origin_bars.index[origin_bars.index < cutoff][:-horizon]
            train = labels[origin].reindex(dates).dropna().astype(int)
            if len(train) < 240:
                continue
            model = fit(features[origin].loc[train.index], train, Experiment(horizon))
            for destination in panel.keys() - {origin}:
                test = labels[destination].loc[cutoff:].dropna().astype(int)
                if len(test):
                    p = model.probability(features[destination].loc[test.index])
                    prior = np.full(len(test), train.mean())
                    rows.append({"origin": origin, "destination": destination, "horizon": horizon,
                                 "test_start": str(cutoff.date()), **scores(test, p),
                                 "prior_brier": scores(test, prior)["brier"]})
    return sorted(rows, key=lambda row: (row["horizon"], row["origin"], row["destination"]))


def run(output: Path, start: str, end: str, horizons=HORIZONS,
        archive: Path | None = None, replay: Path | None = None) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    histories, errors = {}, {}
    tickers = list(dict.fromkeys([*PANEL, *PANEL.values(), "SPY"]))
    archived = archive_histories(archive, tickers, start, end, ARCHIVE_URL) if archive else {}
    for ticker in tickers:
        filename = f"{ticker}-{start}-{end}"
        path = output / f"{filename}{'-archive' if archive else ''}.json"
        try:
            if replay:
                snapshots = [replay / f"{filename}-archive.json", replay / f"{filename}.json"]
                snapshot = next((candidate for candidate in snapshots if candidate.is_file()), None)
                if snapshot is None:
                    raise ValueError(f"No replay snapshot for {ticker} over the requested interval")
                histories[ticker] = read_snapshot(snapshot)
                continue
            if not path.exists():
                if archive and ticker not in archived:
                    raise ValueError(f"{ticker} absent from archive over requested interval")
                save_snapshot(archived[ticker] if archive else load_history(ticker, start, end), path)
            histories[ticker] = read_snapshot(path)
        except ValueError as exc:
            errors[ticker] = str(exc)
    simulation = Simulation()
    report = {
        "seed": SEED, "start": start, "end_exclusive": end, "simulation": asdict(simulation),
        "dependencies": {name: version(name) for name in
                         ("pandas", "numpy", "yfinance", "scikit-learn", "xgboost", "statsmodels")},
        "sources": {name: history.source for name, history in histories.items()}, "errors": errors,
        "runs": [],
    }
    comparisons = []
    for ticker, sector in PANEL.items():
        if ticker not in histories:
            continue
        for horizon in horizons:
            experiment = Experiment(horizon)
            benchmark = histories.get(sector, histories.get("SPY"))
            result = analyze(histories[ticker], experiment, simulation, benchmark)
            joblib.dump(result["fitted_models"], output / f"{ticker}-{horizon}.joblib", compress=3)
            direction = pd.Series(result["test_direction"], index=result["test_labels"].index, name="direction")
            pd.concat([result["test_labels"], result["test_probability"].rename("probability"), direction],
                      axis=1).to_csv(output / f"{ticker}-{horizon}-holdout.csv")
            comparisons.extend(result["comparisons"])
            report["runs"].append({
                "ticker": ticker, "experiment": asdict(experiment), "benchmark": result["benchmark_source"],
                **{key: result[key] for key in ("forecast", "models", "model_errors", "ablation",
                                               "regimes", "drift", "diagnostics", "elapsed_seconds", "comparisons")},
                "importance": result["importance"].to_dict(),
                "backtests": {k: v.metrics for k, v in result["backtests"].items()},
            })
    holm(comparisons)
    report["cross_stock"] = cross_stock(histories, horizons)
    for run_result in report["runs"]:
        for comparison in run_result["comparisons"]:
            comparison["panel_holm_p"] = comparison.pop("holm_p")
    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, list):
            return [clean(v) for v in value]
        if isinstance(value, np.generic):
            return clean(value.item())
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value
    (output / "results.json").write_text(json.dumps(clean(report), indent=2, allow_nan=False),
                                         encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("research_artifacts"))
    parser.add_argument("--start", default="2016-01-01")
    parser.add_argument("--end", default="2025-01-01")
    parser.add_argument("--horizons", nargs="+", type=int, choices=HORIZONS, default=HORIZONS)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--archive", type=Path, help="Local sp500-data prices.parquet release")
    source.add_argument("--replay", type=Path, help="Directory containing existing checksummed snapshots")
    options = parser.parse_args()
    results = run(options.output, options.start, options.end, options.horizons, options.archive, options.replay)
    print(f"Completed {len(results['runs'])} runs. Data errors: {results['errors']}")
    raise SystemExit(0 if len(results["runs"]) == len(PANEL)*len(options.horizons) else 1)

