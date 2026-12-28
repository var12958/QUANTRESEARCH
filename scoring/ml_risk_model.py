"""
Lightweight ML-based financial risk / quality scoring model.
Uses scikit-learn with a small set of interpretable financial features.
Produces a transparent Financial Risk/Quality Score (0–10, higher = better/safer).

This model complements rule-based and LLM scoring — it is NOT the dominant factor.
Features are fully visible to the user.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import os
import json

import numpy as np
from loguru import logger

try:
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import GradientBoostingClassifier
    import joblib
    _SKLEARN_AVAILABLE = True
except ImportError:
    _SKLEARN_AVAILABLE = False
    logger.warning("scikit-learn not installed. ML scoring will be unavailable.")

from data.base_provider import FinancialData, PriceData

MODEL_PATH = "./ml_model/financial_quality_model.joblib"
SCALER_PATH = "./ml_model/financial_quality_scaler.joblib"


@dataclass
class MLScoringResult:
    """Result from the ML financial quality scorer."""
    ml_score: Optional[float] = None            # 0–10, higher = better
    confidence: float = 0.0
    features_used: list[str] = field(default_factory=list)
    feature_values: dict = field(default_factory=dict)
    feature_importance: dict = field(default_factory=dict)
    method: str = "rule_fallback"               # "ml_model" | "rule_fallback"
    notes: str = ""

    def to_dict(self) -> dict:
        return {
            "ml_score": self.ml_score,
            "confidence": self.confidence,
            "features_used": self.features_used,
            "feature_values": self.feature_values,
            "feature_importance": self.feature_importance,
            "method": self.method,
            "notes": self.notes,
        }


def _safe_latest(series: Optional[list]) -> Optional[float]:
    if not series:
        return None
    for item in reversed(series):
        if item.get("value") is not None:
            return item["value"]
    return None


def _safe_growth(series: Optional[list]) -> Optional[float]:
    if not series or len(series) < 2:
        return None
    try:
        r = series[-1]["value"]
        e = series[-2]["value"]
        if e and e != 0 and r is not None:
            return round(((r - e) / abs(e)) * 100, 2)
    except Exception:
        return None
    return None


def _extract_features(financial_data: FinancialData, price_data: Optional[PriceData]) -> dict:
    """
    Extract financial features for ML scoring.
    Returns a dict of {feature_name: value or None}.
    """
    return {
        "revenue_growth_pct": _safe_growth(financial_data.revenue),
        "profit_growth_pct": _safe_growth(financial_data.net_profit),
        "net_margin_latest": _safe_latest(financial_data.net_margin),
        "roe_latest": _safe_latest(financial_data.roe),
        "roce_latest": _safe_latest(financial_data.roce),
        "debt_to_equity": _safe_latest(financial_data.debt_to_equity),
        "fcf_positive": (
            1.0 if (_safe_latest(financial_data.free_cash_flow) or 0) > 0 else 0.0
        ),
        "operating_cf_growth": _safe_growth(financial_data.operating_cash_flow),
        "pe_ratio": price_data.pe_ratio if price_data else None,
        "beta": price_data.beta if price_data else None,
    }


def _rule_based_quality_score(features: dict) -> float:
    """
    Simple rule-based fallback score when ML model is not available.
    Scores from 0–10 based on financial quality indicators.
    """
    score = 5.0  # Start at neutral

    def add(val: Optional[float], good_threshold: float, great_threshold: float,
            bad_threshold: float, weight: float):
        nonlocal score
        if val is None:
            return
        if val >= great_threshold:
            score += weight
        elif val >= good_threshold:
            score += weight * 0.5
        elif val <= bad_threshold:
            score -= weight

    add(features.get("revenue_growth_pct"), 10, 20, 0, 0.8)
    add(features.get("profit_growth_pct"), 10, 20, 0, 0.8)
    add(features.get("net_margin_latest"), 10, 18, 0, 0.6)
    add(features.get("roe_latest"), 12, 18, 5, 0.7)
    add(features.get("roce_latest"), 12, 18, 5, 0.7)

    de = features.get("debt_to_equity")
    if de is not None:
        if de <= 0.5:
            score += 0.5
        elif de >= 3.0:
            score -= 1.0
        elif de >= 1.5:
            score -= 0.5

    fcf = features.get("fcf_positive")
    if fcf == 1.0:
        score += 0.4
    elif fcf == 0.0:
        score -= 0.3

    return round(min(max(score, 0.0), 10.0), 2)


class MLRiskModel:
    """
    Lightweight financial quality scorer.
    Uses a trained GradientBoosting model if available; falls back to rule-based scoring.
    The model is transparent — feature contributions are always shown.
    """

    FEATURE_NAMES = [
        "revenue_growth_pct",
        "profit_growth_pct",
        "net_margin_latest",
        "roe_latest",
        "roce_latest",
        "debt_to_equity",
        "fcf_positive",
        "operating_cf_growth",
        "pe_ratio",
        "beta",
    ]

    # Feature importance weights (used for rule-based and display)
    FEATURE_IMPORTANCE_DISPLAY = {
        "revenue_growth_pct": 0.20,
        "profit_growth_pct": 0.18,
        "roe_latest": 0.15,
        "roce_latest": 0.14,
        "net_margin_latest": 0.12,
        "debt_to_equity": 0.10,
        "fcf_positive": 0.06,
        "operating_cf_growth": 0.05,
        "pe_ratio": 0.00,  # Not used in quality score
        "beta": 0.00,
    }

    def __init__(self):
        self._model = None
        self._scaler = None
        self._model_loaded = False
        self._try_load_model()

    def _try_load_model(self):
        """Try to load a pre-trained model from disk."""
        if not _SKLEARN_AVAILABLE:
            return
        try:
            if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
                self._model = joblib.load(MODEL_PATH)
                self._scaler = joblib.load(SCALER_PATH)
                self._model_loaded = True
                logger.info("ML financial quality model loaded from disk.")
        except Exception as e:
            logger.warning(f"Could not load ML model: {e}. Using rule-based fallback.")

    def score(
        self,
        financial_data: FinancialData,
        price_data: Optional[PriceData] = None,
    ) -> MLScoringResult:
        """
        Compute a financial quality score from 0–10.
        Higher = better quality / lower risk.
        """
        features = _extract_features(financial_data, price_data)
        feature_values = {k: v for k, v in features.items() if v is not None}

        if self._model_loaded and _SKLEARN_AVAILABLE:
            return self._ml_score(features, feature_values)
        else:
            return self._rule_fallback(features, feature_values)

    def _rule_fallback(self, features: dict, feature_values: dict) -> MLScoringResult:
        score = _rule_based_quality_score(features)
        available_count = sum(1 for v in features.values() if v is not None)
        confidence = min(available_count / len(self.FEATURE_NAMES), 1.0) * 0.7

        return MLScoringResult(
            ml_score=score,
            confidence=round(confidence, 2),
            features_used=[k for k, v in features.items() if v is not None],
            feature_values=feature_values,
            feature_importance=self.FEATURE_IMPORTANCE_DISPLAY,
            method="rule_fallback",
            notes=(
                f"ML model not available. Score calculated using rule-based financial quality assessment. "
                f"{available_count}/{len(self.FEATURE_NAMES)} features available."
            ),
        )

    def _ml_score(self, features: dict, feature_values: dict) -> MLScoringResult:
        """Score using the trained ML model."""
        try:
            X = np.array([
                features.get(f, 0.0) or 0.0 for f in self.FEATURE_NAMES
            ]).reshape(1, -1)

            X_scaled = self._scaler.transform(X)
            prob = self._model.predict_proba(X_scaled)[0]
            # Map probability of high-quality class to 0–10
            ml_score = round(prob[1] * 10, 2)

            importance = {}
            if hasattr(self._model, "feature_importances_"):
                for name, imp in zip(self.FEATURE_NAMES, self._model.feature_importances_):
                    importance[name] = round(float(imp), 4)

            available_count = sum(1 for v in features.values() if v is not None)
            confidence = min(available_count / len(self.FEATURE_NAMES), 1.0) * 0.85

            return MLScoringResult(
                ml_score=ml_score,
                confidence=round(confidence, 2),
                features_used=[k for k, v in features.items() if v is not None],
                feature_values=feature_values,
                feature_importance=importance or self.FEATURE_IMPORTANCE_DISPLAY,
                method="ml_model",
                notes=f"Gradient Boosting model. {available_count}/{len(self.FEATURE_NAMES)} features available.",
            )
        except Exception as e:
            logger.error(f"ML scoring error: {e}. Falling back to rules.")
            return self._rule_fallback(features, feature_values)
