# Daily stock direction with historical price and volume

## 1. Abstract

This study tests whether price and volume features improve predictions of adjusted-close direction in a fixed panel of five US stocks. The design reserves a chronological holdout, calibrates probabilities within development data and evaluates long-only strategies at delayed opens. Logistic regression improved on the majority-prior Brier score in 4 of 15 holdouts. None of the 120 paired comparisons showed an improvement after Holm adjustment, and the logistic strategy beat buy-and-hold in 1 of 15 net simulations.

## 2. Problem statement

At the close of session t, estimate whether adjusted close at session t+h exceeds adjusted close at t. The negative class includes equal closes. Horizons are 1, 5 and 10 observed trading sessions.

## 3. Research questions

Do technical indicators, rolling statistics and relative volume add information beyond returns? Do classifiers improve baseline probabilities and produce viable hypothetical returns after costs? How do forecast and transfer results vary by holding horizon, volatility regime, and year?

## 4. Related work

Fama's review frames weak-form efficiency around the information in historical prices. ADF tests offer a diagnostic for the unit-root null. Moving-block resampling preserves local dependence, and Holm adjustment controls family-wise error across the reported paired comparisons. [Fama](https://doi.org/10.1111/j.1540-6261.1970.tb00518.x) · [Dickey and Fuller](https://doi.org/10.1080/01621459.1979.10482531) · [Künsch](https://doi.org/10.1214/aos/1176347265) · [Holm](https://www.jstor.org/stable/4615733)

## 5. Dataset

The fixed panel covers AAPL (technology), JPM (financials), XOM (energy), UNH (health care), and WMT (consumer staples), with XLK, XLF, XLE, XLV, and XLP respectively. The requested date interval is 2016-01-01 through 2024-12-31 inclusive. All five equities and six ETFs provided 2,264 sessions each, with Yahoo as the upstream source. The archive was retrieved on 2026-12-12 UTC. The run records snapshot hashes. [sp500-data release](https://github.com/Johnbrick123/sp500-data/releases/tag/data)

## 6. Methodology

The first 40 observations supply rolling feature warm-up. The final 20% of labeled dates form the holdout. An h-session gap ensures every development label matures before the next evaluation block begins. Two forward folds rank candidates by Brier loss for native-probability estimators and classification error for SVM. The third fold calibrates model scores before the final development refit. Holdout results cannot alter the selected candidate or the calibration fit. Probability estimates remain conditional on this setup.

## 7. Experimental setup

Random seed 42 governs seeded estimators, permutations and bootstrap draws. The prespecified primary classifier is logistic regression. Each ticker and horizon evaluates all seven model families and a nested logistic ablation of return, technical, rolling risk/benchmark and relative-volume features. The cross-stock exercise fits one origin stock at a time using only dates whose labels were known before a common cutoff, then scores the other stocks. It uses benchmark-free features to keep origin and destination definitions consistent.

## 8. Results

The archive yielded 15 ticker–horizon runs with all 7 model families. The table reports equal-weight means across the five equities at each horizon. ROC-AUC uses ranked probabilities, including conditional probabilities for the recent-direction baseline.

| Horizon | Model | Accuracy | Balanced accuracy | ROC-AUC | Brier |
|---:|---|---:|---:|---:|---:|
| 1 | majority | 0.5461 | 0.5000 | 0.5000 | 0.2486 |
| 1 | direction | 0.5227 | 0.5170 | 0.4830 | 0.2490 |
| 1 | logistic | 0.5124 | 0.5057 | 0.5133 | 0.2496 |
| 1 | forest | 0.5065 | 0.4977 | 0.5058 | 0.2496 |
| 1 | boosting | 0.4948 | 0.4970 | 0.4702 | 0.2507 |
| 1 | xgboost | 0.4917 | 0.4884 | 0.4731 | 0.2506 |
| 1 | svm | 0.5047 | 0.4942 | 0.5020 | 0.2502 |
| 5 | majority | 0.5775 | 0.5000 | 0.5000 | 0.2445 |
| 5 | direction | 0.5153 | 0.5060 | 0.4985 | 0.2448 |
| 5 | logistic | 0.4811 | 0.5153 | 0.5289 | 0.2548 |
| 5 | forest | 0.5027 | 0.4957 | 0.5286 | 0.2567 |
| 5 | boosting | 0.4910 | 0.4902 | 0.4853 | 0.2567 |
| 5 | xgboost | 0.4941 | 0.4946 | 0.4899 | 0.2570 |
| 5 | svm | 0.4874 | 0.5097 | 0.5221 | 0.2605 |
| 10 | majority | 0.6217 | 0.5000 | 0.5000 | 0.2366 |
| 10 | direction | 0.5142 | 0.4999 | 0.4910 | 0.2368 |
| 10 | logistic | 0.5210 | 0.5190 | 0.5273 | 0.2517 |
| 10 | forest | 0.5251 | 0.5114 | 0.5574 | 0.2542 |
| 10 | boosting | 0.5088 | 0.5101 | 0.5191 | 0.2585 |
| 10 | xgboost | 0.5160 | 0.5023 | 0.5308 | 0.2590 |
| 10 | svm | 0.5526 | 0.5115 | 0.5197 | 0.2597 |

Logistic regression improved the majority-prior Brier score in 4/15 runs, and averaged 50.5% holdout accuracy across all horizons. Transfer improved the origin-stock prior in 20/60 ordered origin→destination comparisons. The transfer comparisons share observations and are descriptive.

Mean holdout Brier score for nested logistic feature sets (lower is better).

| Horizon | Returns | + Technical | + Statistics and benchmark | + Relative volume |
|---:|---:|---:|---:|---:|
| 1 | 0.2504 | 0.2503 | 0.2496 | 0.2496 |
| 5 | 0.2533 | 0.2571 | 0.2551 | 0.2548 |
| 10 | 0.2509 | 0.2536 | 0.2516 | 0.2517 |

Mean logistic in-sample accuracy was 51.6%. Mean high- and low-volatility Brier losses were 0.2520 and 0.2525, respectively. Regimes use each stock's development volatility median. Year-level scores and per-run feature importance are in the JSON.

Full model metrics, calibration summaries, holdout dates and transfer results are in [results.json](research_artifacts/results.json).

## 9. Statistical analysis

Pearson and Spearman feature correlations use development data. Paired moving-block inference tests the holdout Brier improvement against a baseline or preceding ablation. The block length is the greater of ten sessions and twice the label horizon. Intervals are percentile intervals. P-values use an approximately centered bootstrap, with Holm adjustment across the experiment panel. Diagnostic ADF p-values and feature permutation scores are exploratory. Return series rejected the ADF unit-root null at an unadjusted 5% level for 5/5 equities. Across 120 paired comparisons, 0 improvements reached panel-adjusted p < 0.05.

## 10. Backtesting

A $10,000 long-only portfolio trades at the following session's adjusted-open proxy. Entry requires estimated P(up) above 0.55, and exit requires estimated P(up) below 0.45. The strategy uses a 10 bp fee and 5 bp slippage per fill. The gross comparison sets both to zero. Positions remain marked to market at the holdout end and no exit cost is assumed on an open position. Benchmarks include cash, exposure to the stock, 20/50 SMA, logistic and available sector ETF exposure. Zero interest on cash and 252 sessions per year are assumed.

| Horizon | Ticker | Logistic gross | Logistic net | Buy-and-hold net | 20/50 SMA net | Sector net |
|---:|---|---:|---:|---:|---:|---:|
| 1 | AAPL | 0.00% | 0.00% | 58.86% | 40.45% | 62.30% |
| 1 | JPM | 0.00% | 0.00% | 97.24% | 41.94% | 57.51% |
| 1 | UNH | 8.86% | 8.05% | 7.27% | -26.61% | 9.97% |
| 1 | WMT | 57.12% | 56.88% | 94.41% | 52.20% | 12.24% |
| 1 | XOM | 6.46% | 6.30% | 7.01% | -5.81% | 13.66% |
| 5 | AAPL | 0.00% | 0.00% | 61.44% | 42.73% | 66.49% |
| 5 | JPM | 81.43% | 81.16% | 90.80% | 41.39% | 55.79% |
| 5 | UNH | 0.00% | 0.00% | 7.76% | -26.61% | 11.52% |
| 5 | WMT | 16.59% | 15.20% | 96.90% | 51.83% | 13.63% |
| 5 | XOM | 5.64% | 5.48% | 5.48% | -5.81% | 10.40% |
| 10 | AAPL | 3.24% | 2.93% | 66.21% | 46.95% | 75.54% |
| 10 | JPM | 0.00% | 0.00% | 95.57% | 42.09% | 63.08% |
| 10 | UNH | 0.00% | 0.00% | 10.03% | -24.76% | 14.07% |
| 10 | WMT | 88.28% | 87.15% | 108.55% | 59.43% | 17.63% |
| 10 | XOM | 16.16% | 15.99% | 15.99% | -5.81% | 22.26% |

Mean net simulation returns across all runs were forest 14.88%, boosting 23.42%, xgboost 25.91%, svm 23.29%, Logistic 18.61%, Buy and hold 54.90%, 20/50 SMA 21.57%, Cash 0.00%. These are averages of separate simulations over overlapping periods. Logistic had positive net returns in 9/15 runs and beat buy-and-hold in 1/15. Costs reduced logistic gross return in 9/15 runs.

## 11. Discussion

Mean Brier loss for every model was at least as high as the majority prior at each horizon. The strongest mean ROC-AUC was 0.5574 for the 10-session random forest, whose Brier loss exceeded the one from the majority prior. Relative volume changed mean logistic Brier by at most 0.0003 at the reported precision, with mixed direction across horizons. The backtest period rewarded passive exposure on this panel, so positive strategy returns provide limited evidence of forecasting value.

## 12. Limitations

The fixed list has survivorship and selection exposure. The archives provide retrospectively adjusted data and omit point-in-time filing and news histories. Without exchange calendar verification, labels count observed valid sessions. The bootstrap assumes local dependence is represented by the selected block sizes. The simulator uses fractional units and approximate fills. Company-research citations receive structural checks and retrieved evidence context. Independent claim entailment and agent reliability across a labeled corpus require a separate evaluation.

## 13. Conclusion

The five-stock experiment found limited evidence that historical price and volume improve daily direction probabilities or delayed-open trading performance. The small convenience panel and overlapping test dates leave uncertainty about generalization.

## 14. References

- Fama, E. F. (1970). Efficient Capital Markets: A Review of Theory and Empirical Work. [Journal of Finance](https://doi.org/10.1111/j.1540-6261.1970.tb00518.x)
- Dickey, D. A., and Fuller, W. A. (1979). Distribution of the Estimators for Autoregressive Time Series with a Unit Root. [Journal of the American Statistical Association](https://doi.org/10.1080/01621459.1979.10482531)
- Künsch, H. R. (1989). The Jackknife and the Bootstrap for General Stationary Observations. [Annals of Statistics](https://doi.org/10.1214/aos/1176347265)
- Holm, S. (1979). A Simple Sequentially Rejective Multiple Test Procedure. [Scandinavian Journal of Statistics](https://www.jstor.org/stable/4615733)

