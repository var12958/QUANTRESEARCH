"""Runs deterministic quantitative research outside the narrative model."""
from dataclasses import dataclass
from pathlib import Path
import re

from loguru import logger

from quant.config import Experiment, Simulation
from quant.data import History, load_history, read_snapshot
from quant.research import analyze


@dataclass(frozen=True)
class QuantRequest:
    ticker: str
    start: str
    end: str
    benchmark: str = ""
    experiment: Experiment = Experiment()
    simulation: Simulation = Simulation()
    archive_snapshot: bool = False


def _history(ticker: str, request: QuantRequest) -> History:
    if not request.archive_snapshot:
        return load_history(ticker, request.start, request.end)
    ticker = ticker.strip().upper()
    if not re.fullmatch(r"[A-Z0-9^][A-Z0-9.^=\-]{0,29}", ticker):
        raise ValueError("Invalid ticker")
    for value in (request.start, request.end):
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            raise ValueError("Snapshot dates must be in YYYY-MM-DD form")
    snapshot = Path("research_artifacts") / f"{ticker}-{request.start}-{request.end}-archive.json"
    if not snapshot.is_file():
        raise ValueError(f"No local archive snapshot for {ticker} over those dates")
    return read_snapshot(snapshot)


class QuantitativePredictionAgent:
    def run(self, request: QuantRequest) -> dict:
        history = _history(request.ticker, request)
        benchmark, error = None, None
        if request.benchmark:
            try:
                benchmark = _history(request.benchmark, request)
            except ValueError as exc:
                logger.warning("Benchmark unavailable: {}", exc)
                error = str(exc)
        result = analyze(history, request.experiment, request.simulation, benchmark)
        result["benchmark_error"] = error
        return result

