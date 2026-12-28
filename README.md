# AI Multi-Agent Stock Researcher

This Streamlit application combines company research with a quantitative lab for daily stock-direction experiments. The lab estimates whether dividend- and split-adjusted close will rise over 1, 5, or 10 trading sessions. It evaluates historical forecasts and simulates long-only strategies on historical data.

## Run locally

These commands set up and launch the app with Python 3.12 on Windows from the project directory.

```powershell
py -3.12 -m venv .venv-research
.\.venv-research\Scripts\python -m pip install -r requirements.txt
.\.venv-research\Scripts\python -m pytest -q
.\.venv-research\Scripts\python -m streamlit run app.py
```

The local `.venv-research` installation was used for verification. The experiment's dependency lock records the versions used for the reported results. [Dependency lock](research_artifacts/requirements-lock.txt)

Choose **Quantitative lab**. Enter a Yahoo ticker such as `AAPL` or `TCS.NS`, use at least two years of daily bars, and select a horizon and model. The end date is exclusive. A sector ETF or market ticker is optional. The form configures the simulation's capital, fee and probability threshold before viewing the evaluation. Costs, slippage, delay, allocation and the rolling training window are configurable in Python.

The original **Company research** workspace accepts an Indian company name or NSE ticker. **Research focus** routes requests such as “valuation and peer comparison” or “forecast and risk.” A blank focus runs the original seven specialists. The industry specialist is opt-in through the focus field. Company research can use a local Ollama model when `OLLAMA_MODEL` is set in `.env`; the default server is `http://localhost:11434`. Known-ticker identification and quantitative research do not need model credentials. Gemini and Tavily remain optional through the existing environment variables.

## Architecture

```mermaid
flowchart LR
    UI[Streamlit] --> Manager[Research Manager]
    Manager --> Specialists[Company research specialists]
    Specialists --> Evidence[Source tracker and evidence retrieval]
    Evidence --> Lead[Lead synthesis]
    Manager --> Quant[Quantitative Prediction Agent]
    Quant --> Data[Validated and cached daily bars]
    Data --> Features[Causal daily features]
    Features --> Models[Purged selection and calibration]
    Models --> Holdout[Out-of-sample evaluation]
    Holdout --> Simulation[Delayed-open simulator]
    Lead --> Critic[Verification Agent]
    Holdout --> Critic
    Simulation --> UI
    Critic --> UI
```

Fundamental and Financial assess business performance and reported statements. Valuation covers price ratios, Technical covers price trends, Risk flags exposures, News reviews recent coverage, Management covers governance and management commentary, and Industry retrieves peer and sector evidence. The Quantitative Prediction Agent runs the deterministic Python pipeline. The manager's evidence retriever ranks cited snippets with TF-IDF and passes them to the narrative model. The quantitative critic checks provenance, time ordering, reported test metrics and baseline performance directly.

## Datasets and experiments

Live OHLCV, dividends and splits come from Yahoo Finance through yfinance. Company research also uses the existing statement, market and news services. Daily bars use exchange-local calendar dates, duplicate sessions are resolved, and missing or malformed required fields reject the snapshot. Missing optional benchmark features remain unavailable. Cached snapshots carry a retrieval date and SHA-256. The adjustment ratio maps OHLC into adjusted-close units for indicators and execution. Historical fundamentals and news are kept out of the model because the current services do not supply a verified archival release and revision history. A conservative release-time join is provided for data that does.

The default experiment runs AAPL, JPM, XOM, UNH and WMT against industry ETF benchmarks.

```powershell
.\.venv-research\Scripts\python -m quant.experiments
```

The archive option accepts the local Parquet file from the public release. [sp500-data release](https://github.com/Johnbrick123/sp500-data/releases/tag/data)

```powershell
.\.venv-research\Scripts\python -m quant.experiments --archive prices.parquet
```

The runner saves data snapshots, fitted pipelines, holdout predictions and comparative metrics in `research_artifacts/`. Joblib artifacts require the recorded dependency versions and should only be loaded from trusted sources. An archived forecast is dated to the snapshot's last session. The fixed archive snapshots are selectable from the dashboard when present.

The replay option reads the included snapshots locally.

```powershell
.\.venv-research\Scripts\python -m quant.experiments --replay research_artifacts --output replay_artifacts
```

## Experimental findings

The archive experiment generated 15 ticker–horizon holdouts with seven model families, plus 60 transfer comparisons. Logistic improved majority-prior Brier loss in 4 of 15 holdouts and beat buy-and-hold in 1 of 15 net simulations. None of the 120 paired comparisons showed an improvement after panel-wide Holm adjustment. See the [research report](RESEARCH_REPORT.md) and [complete metrics](research_artifacts/results.json).

## Methodology

Features include simple, log and lagged returns, momentum, rolling averages, SMA, EMA, RSI, MACD, Bollinger bands, ATR, rolling volatility, skewness and kurtosis, relative volume, rolling z-scores, and lag-aligned benchmark beta and correlation. Scale-free price features reduce dependence on nominal share prices and constant retrospective split factors. The first 40 rows provide indicator warm-up.

The last 20% of labeled sessions form a frozen holdout. Horizon-length gaps keep labels from crossing evaluation boundaries. Within development data, two expanding or rolling forward folds select hyperparameters and the third supplies out-of-sample scores for sigmoid calibration. The selected model is refit on development data, then applied to the holdout and to the last available feature row. Median imputation and scaling are fitted inside each train window. Classifiers include a majority prior, recent-direction heuristic, logistic regression, random forest, gradient boosting, XGBoost and SVM. Holdout Brier score, log loss and reliability plots report probability performance.

Analysis includes return diagnostics, ADF stationarity testing, Pearson and Spearman correlations, feature permutation importance, logistic feature-group ablations, volatility regimes, year-by-year metrics and single-origin cross-stock transfer. Paired moving-block comparisons use at least ten sessions per block and Holm adjustment across the experiment panel. Importance and regime results are descriptive findings.

The simulator sizes one position as a configurable fraction of cash. A close signal can enter or exit at a later open and a signal between thresholds leaves the position unchanged. Buy-and-hold, 20/50 SMA crossover, cash, sector/market and logistic strategies use the same evaluation dates and execution assumptions. Fees and slippage apply at each fill. Open positions are marked to the last adjusted close. Annualization assumes 252 trading sessions and a zero risk-free rate. See the [research report](RESEARCH_REPORT.md) for experiments, findings and limitations.

## Limits and follow-up research

This is a small convenience panel of surviving US companies. Price data can be revised, adjusted opens approximate total-return execution, and fixed fees omit liquidity constraints, taxes, borrow, financing and market impact. Historical volatility and probability calibration can change across regimes. Future work includes point-in-time filing and news archives, a historical constituents universe, exchange-calendar checks, independently verified source claims and a larger, pre-registered replication.

"# QUANTRESEARCH" 
