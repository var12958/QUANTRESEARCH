import numpy as np
import pandas as pd
import pytest

from agents.validation_agent import ValidationAgent
from quant.backtest import simulate
from quant.config import Experiment, Simulation
from quant.data import History, align_published, validate_bars
from quant.features import make_features, target
from quant.models import folds
from quant.research import analyze


@pytest.fixture
def bars():
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2018-01-01", periods=420)
    close = pd.Series(100 * np.exp(rng.normal(0, .02, len(dates)).cumsum()), index=dates)
    return pd.DataFrame({"Open": close, "High": close*1.01, "Low": close*.99, "Close": close,
                         "Adj Close": close, "Volume": rng.integers(1000, 3000, len(close))})


def test_validation_and_features_are_causal(bars):
    validated = validate_bars(pd.concat([bars.iloc[[0]], bars.iloc[::-1]]))
    assert validated.index.equals(bars.index)
    assert len(validated) == len(bars)
    prefix = make_features(validated.iloc[:200])
    pd.testing.assert_frame_equal(prefix, make_features(validated).iloc[:200], check_freq=False)
    assert prefix.price_return.iloc[-1] == pytest.approx(bars.Close.iloc[199] / bars.Close.iloc[198] - 1)
    assert prefix.technical_atr_relative.iloc[-1] > 0
    bad = bars.copy()
    bad.iloc[5, 0] = np.nan
    with pytest.raises(ValueError, match="invalid sessions"):
        validate_bars(bad)


@pytest.mark.parametrize("horizon", [1, 5, 10])
def test_purge_and_labels(bars, horizon):
    labels = target(bars.Close, horizon)
    assert labels.iloc[-horizon:].isna().all()
    assert labels.iloc[0] == int(bars.Close.iloc[horizon] > bars.Close.iloc[0])
    for rolling in (None, 100):
        for train, valid in folds(350, horizon, rolling):
            assert train[-1] + horizon < valid[0]
            if rolling:
                assert len(train) <= rolling


def test_after_close_release_is_never_joined_to_same_session(bars):
    records = pd.DataFrame({"published_at": ["2018-01-02T22:00:00Z"], "eps": [3.]})
    result = align_published(bars.index[:4], records)
    assert np.isnan(result.loc["2018-01-02", "eps"])
    assert result.loc["2018-01-03", "eps"] == 3.
    records["published_at"] = ["2018-01-02"]
    with pytest.raises(ValueError, match="timezone"):
        align_published(bars.index[:4], records)


def test_delay_and_costs(bars):
    sample = bars.iloc[:5].copy()
    sample[["Open", "Close", "Adj Close"]] = 100.
    signal = pd.Series([1, 0], index=sample.index[:2])
    config = Simulation(capital=1000, cost_bps=10, slippage_bps=0, delay=2)
    backtest = simulate(sample, signal, config)
    assert backtest.trades.date.tolist() == list(sample.index[2:4])
    assert backtest.equity.iloc[0] == 1000
    assert backtest.equity.iloc[-1] == pytest.approx(1000 * .999 / 1.001)
    assert backtest.metrics["fees"] > 0
    pd.testing.assert_series_equal(backtest.equity, simulate(sample, signal, config).equity)


def test_pipeline_and_critic(bars):
    history = History(bars, {"ticker": "TEST", "url": "https://example.org/test",
                             "retrieved_at": "2025-01-01T00:00:00+00:00"})
    outcome = analyze(history, Experiment(5), Simulation(), full=False)
    assert outcome["test_probability"].index.equals(outcome["test_labels"].index)
    assert outcome["forecast"]["train_last_label_date"] < outcome["forecast"]["test_start"]
    assert not ValidationAgent.verify_quantitative(outcome)["issues"]
    outcome["models"]["logistic"]["accuracy"] = 42
    assert "accuracy failed recomputation" in " ".join(ValidationAgent.verify_quantitative(outcome)["issues"])


def test_manager_routing():
    from workflow.research_graph import ResearchPipeline
    assert ResearchPipeline.route("Forecast, sector, and cash flow") == {"quantitative", "industry", "financial"}


def test_evidence_retrieval_and_missing_citation_flag():
    from rag.retriever import RAGRetriever

    cited = {"claim": "Revenue growth", "source_url": "https://example.org/filing", "confidence": 1}
    unsupported = {"claim": "Forecast profit rose", "confidence": 1}
    retrieved = RAGRetriever().retrieve("revenue", "TEST", evidence=[cited, unsupported])
    assert retrieved == [cited]
    validation = ValidationAgent().validate({"final_score": 5, "evidence": [cited, unsupported]})
    assert any("Forecast profit rose" in issue for issue in validation["issues_found"])


def test_ollama_json_contract(monkeypatch):
    from unittest.mock import Mock
    import requests
    import config
    from agents.base_agent import BaseAgent

    monkeypatch.setattr(config, "OLLAMA_MODEL", "local-model")
    monkeypatch.setattr(config, "OLLAMA_BASE_URL", "http://localhost:11434")
    response = Mock()
    response.json.return_value = {"response": '{"summary":"test response"}'}
    post = Mock(return_value=response)
    monkeypatch.setattr(requests, "post", post)
    assert BaseAgent()._call_llm("Summarize evidence") == {"summary": "test response"}
    assert post.call_args.args == ("http://localhost:11434/api/generate",)
    assert post.call_args.kwargs["json"]["format"] == "json"


def test_train_transform_is_invariant_to_untouched_holdout(bars):
    history = History(bars, {"ticker": "TEST"})
    original = analyze(history, Experiment(1, rolling_window=200), Simulation(), full=False)
    changed = bars.copy()
    end = pd.Timestamp(original["forecast"]["test_start"])
    changed.loc[end:, "Volume"] *= 2
    changed.loc[end:, ["Open", "High", "Low", "Close", "Adj Close"]] *= 1.1
    repeated = analyze(History(changed, history.source), Experiment(1, rolling_window=200),
                       Simulation(), full=False)
    old = original["fitted_models"]["logistic"].estimator
    new = repeated["fitted_models"]["logistic"].estimator
    np.testing.assert_array_equal(old.named_steps["standardscaler"].mean_,
                                  new.named_steps["standardscaler"].mean_)
    np.testing.assert_array_equal(old.named_steps["logisticregression"].coef_,
                                  new.named_steps["logisticregression"].coef_)

