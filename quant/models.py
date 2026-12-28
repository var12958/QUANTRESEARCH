"""Purged model selection, validation-only calibration and a sealed test split."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
    confusion_matrix, f1_score, log_loss, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from quant.config import Experiment, SEED


def scores(y, probability, direction=None) -> dict:
    pred = np.asarray(probability) > .5 if direction is None else direction
    both = len(np.unique(y)) == 2
    return {
        "n": len(y), "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred) if both else None,
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, probability) if both else None,
        "pr_auc": average_precision_score(y, probability) if both else None,
        "log_loss": log_loss(y, probability, labels=[0, 1]),
        "brier": brier_score_loss(y, probability),
        "confusion": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def candidates(name: str) -> list:
    if name == "majority":
        return [DummyClassifier(strategy="prior")]
    if name == "logistic":
        penalty = ({"alpha": 20} if "alpha" in LogisticRegression().get_params()
                   else {"C": .05})
        return [LogisticRegression(max_iter=1000, **penalty), LogisticRegression(max_iter=1000)]
    if name == "forest":
        return [RandomForestClassifier(n_estimators=100, max_depth=d, min_samples_leaf=12,
                                       n_jobs=2, random_state=SEED) for d in (3, 6)]
    if name == "boosting":
        return [GradientBoostingClassifier(n_estimators=n, max_depth=2, random_state=SEED)
                for n in (40, 100)]
    if name == "svm":
        return [SVC(C=c, cache_size=128) for c in (.1, 1)]
    if name == "xgboost":
        from xgboost import XGBClassifier
        return [XGBClassifier(n_estimators=100, max_depth=d, learning_rate=.05,
                              n_jobs=2, random_state=SEED) for d in (2, 4)]
    raise ValueError(f"Unknown estimator {name}")


def folds(n: int, horizon: int, rolling_window: int | None = None) -> list:
    return list(TimeSeriesSplit(n_splits=3, gap=horizon, test_size=n // 6,
                                max_train_size=rolling_window).split(np.arange(n)))


def _raw(estimator, x: pd.DataFrame) -> np.ndarray:
    if hasattr(estimator, "decision_function"):
        return np.asarray(estimator.decision_function(x))
    p = estimator.predict_proba(x)[:, 1].clip(1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


@dataclass
class FittedModel:
    estimator: object
    calibrator: LogisticRegression | None
    columns: list[str]
    name: str
    candidate: int = 0
    historical_rates: tuple[float, float] = (.5, .5)

    def probability(self, x: pd.DataFrame, *, calibrated: bool = True) -> np.ndarray:
        x = x.loc[:, self.columns]
        if self.name == "direction":
            return np.where(x["price_return"] > 0, self.historical_rates[1], self.historical_rates[0])
        if self.calibrator is not None and calibrated:
            return self.calibrator.predict_proba(_raw(self.estimator, x).reshape(-1, 1))[:, 1]
        if not hasattr(self.estimator, "predict_proba"):
            raise ValueError("SVM requires validation-based probability calibration")
        return self.estimator.predict_proba(x)[:, 1]

    def direction(self, x: pd.DataFrame) -> np.ndarray:
        if self.name == "direction":
            return x["price_return"].gt(0).to_numpy(dtype=int)
        return (self.probability(x) > .5).astype(int)


def fit(x: pd.DataFrame, y: pd.Series, spec: Experiment) -> FittedModel:
    if spec.model == "direction":
        recent = x["price_return"].iloc[-(spec.rolling_window or len(x)):]
        rates = tuple((y.loc[group.index].sum() + 1)/(len(group) + 2)
                      for group in (recent[recent.le(0)], recent[recent.gt(0)]))
        return FittedModel(None, None, list(x), spec.model, historical_rates=rates)
    if len(x) < 240 or y.nunique() != 2:
        raise ValueError("Need at least 240 development samples with both target classes")
    estimators = [
        make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), model)
        for model in candidates(spec.model)
    ]
    splits = folds(len(x), spec.horizon, spec.rolling_window)
    selection, calibration = splits[:-1], splits[-1]
    losses = []
    for estimator in estimators:
        fold_losses = []
        for train, valid in selection:
            if y.iloc[train].nunique() != 2:
                raise ValueError("Each training window must contain both classes")
            estimator.fit(x.iloc[train], y.iloc[train])
            if hasattr(estimator, "predict_proba"):
                fold_losses.append(brier_score_loss(y.iloc[valid], estimator.predict_proba(x.iloc[valid])[:, 1]))
            else:
                fold_losses.append(1 - accuracy_score(y.iloc[valid], estimator.predict(x.iloc[valid])))
        losses.append(np.mean(fold_losses))
    best = int(np.argmin(losses))
    estimator = clone(estimators[best])
    calibrator = None
    if spec.model != "majority":
        train, valid = calibration
        if y.iloc[train].nunique() != 2 or y.iloc[valid].nunique() != 2:
            raise ValueError("Calibration requires both target classes in train and validation")
        estimator.fit(x.iloc[train], y.iloc[train])
        raw = _raw(estimator, x.iloc[valid]).reshape(-1, 1)
        calibrator = LogisticRegression(max_iter=1000).fit(raw, y.iloc[valid])
    window = spec.rolling_window or len(x)
    estimator.fit(x.iloc[-window:], y.iloc[-window:])
    return FittedModel(estimator, calibrator, list(x), spec.model, best)

