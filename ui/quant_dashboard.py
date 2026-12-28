"""The quantitative workspace in the existing Streamlit app."""
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from agents.quantitative_agent import QuantRequest
from quant.config import Experiment, HORIZONS, MODELS, Simulation


def render_quant_dashboard(manager) -> None:
    st.title("Quantitative stock research")
    archive = False
    if Path("research_artifacts/AAPL-2016-01-01-2025-01-01-archive.json").exists():
        archive = st.selectbox("Historical data source", ("Research archive", "Yahoo Finance")) == "Research archive"
    with st.form("quant_research"):
        ticker, benchmark = st.columns(2)
        start, end = st.columns(2)
        horizon, model, window = st.columns(3)
        capital, costs, threshold = st.columns(3)
        request = QuantRequest(
            ticker.text_input("Yahoo Finance ticker", "AAPL"),
            str(start.date_input("Start date", date(2016, 1, 1))),
            str(end.date_input("End date (exclusive)", date(2025, 1, 1) if archive else date.today(),
                               key=f"quant_end_{archive}")),
            benchmark.text_input("Market or sector benchmark", "SPY"),
            Experiment(horizon.selectbox("Horizon (trading sessions)", HORIZONS),
                       model.selectbox("Forecast model", MODELS, index=2),
                       504 if window.checkbox("Use 504-session rolling training") else None),
            Simulation(capital.number_input("Initial capital", min_value=1., value=10_000.),
                       costs.number_input("Trading fee (basis points)", 0., 500., 10.),
                       entry=threshold.slider("Long entry threshold", .5, 1., .55)),
            archive_snapshot=archive,
        )
        submitted = st.form_submit_button("Run research", type="primary")
    if submitted:
        with st.spinner("Training models and evaluating the held-out period…"):
            st.session_state.quant_result = manager.run_quantitative(request)
    result = st.session_state.get("quant_result")
    if result is None:
        return
    if result["status"] != "completed":
        st.error(result["error"])
        return
    forecast = result["forecast"]
    ticker = result["source"]["ticker"]
    st.header(ticker)
    prices, prediction, trading, evidence = st.tabs(
        ["Price and indicators", "Forecast and validation", "Hypothetical backtest", "Evidence"]
    )
    with prices:
        bars = result["bars"]
        close = bars["Adj Close"]
        st.plotly_chart(px.line(pd.DataFrame({"Adjusted close": close, "20-day SMA": close.rolling(20).mean(),
                                              "50-day SMA": close.rolling(50).mean()})))
        st.line_chart(result["features"][["technical_rsi"]])
        st.line_chart(result["features"][["risk_volatility", "technical_atr_relative"]])
    with prediction:
        left, right = st.columns(2)
        left.metric(f"{forecast['horizon']}-session model direction", forecast["direction"])
        right.metric("Estimated probability of an increase", f"{forecast['up_probability']:.1%}")
        st.caption(f"{forecast['model']} estimate as of {forecast['as_of']} · "
                   f"historical holdout {forecast['test_start']} through {forecast['test_end']}")
        if forecast["weak_baseline_comparison"]:
            st.warning("Holdout Brier loss did not beat the majority prior.")
        for limitation in forecast["limitations"]:
            st.caption(limitation)
        st.write("Holdout accuracy block interval", forecast["accuracy_block_ci"])
        models = pd.DataFrame.from_dict(result["models"], orient="index")
        st.dataframe(models.drop(columns="confusion"))
        for name, error in result["model_errors"].items():
            st.warning(f"{name}: {error}")
        if not result["importance"].empty:
            st.plotly_chart(px.bar(result["importance"].head(10), orientation="h",
                                   labels={"value": "Increase in Brier loss after permutation"}))
        chart, matrix = st.columns(2)
        for name, curve in result["curves"].items():
            chart.plotly_chart(px.line(x=curve.index, y=curve, title=name))
        matrix.plotly_chart(px.imshow(result["models"][forecast["model"]]["confusion"],
                                      text_auto=True, x=["Flat/down", "Up"], y=["Flat/down", "Up"],
                                      labels={"x": "Predicted", "y": "Observed"}))
        if not result["reliability"].empty:
            matrix.plotly_chart(px.scatter(result["reliability"], x="estimated", y="observed",
                                            title="Holdout probability calibration"))
        with st.expander("Ablation, regimes and drift"):
            for key in ("ablation", "regimes", "drift"):
                st.write(key.title())
                st.dataframe(pd.DataFrame.from_dict(result[key], orient="index").drop(
                    columns="confusion", errors="ignore"))
            st.dataframe(pd.DataFrame(result["comparisons"]))
    with trading:
        backtests = result["backtests"]
        settings = result["simulation"]
        st.caption(f"Fills follow signals by {settings['delay']} session(s) at the adjusted open. "
                   f"Each fill includes {settings['cost_bps']:g} bp fees and {settings['slippage_bps']:g} bp slippage. "
                   "Annualization uses 252 sessions and a zero risk-free rate.")
        st.line_chart(pd.DataFrame({name: test.equity for name, test in backtests.items()}))
        st.line_chart(pd.DataFrame({name: test.drawdown for name, test in backtests.items()}))
        st.dataframe(pd.DataFrame({name: test.metrics for name, test in backtests.items()}).T)
        st.dataframe(backtests["Model"].trades)
    with evidence:
        st.write(f"Quantitative Prediction Agent completed in {result['elapsed_seconds']:.2f} seconds.")
        for source in (result["source"], result["benchmark_source"]):
            if source:
                st.link_button(f"{source['ticker']} historical data", source["url"])
                st.caption(f"Retrieved {source['retrieved_at']} · SHA-256 {source['sha256']}")
        if result["benchmark_error"]:
            st.warning(result["benchmark_error"])
        st.write("Verification findings", result["verification"])
        st.write("Return diagnostics", result["diagnostics"])
        with st.expander("Development feature correlations"):
            for name, frame in result["correlation"].items():
                st.write(name.title())
                st.dataframe(frame)

