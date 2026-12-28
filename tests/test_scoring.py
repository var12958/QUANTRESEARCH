"""
Tests for the scoring engine and rules.
Run with: pytest tests/ -v
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest
from scoring.scoring_engine import ScoringEngine, AgentScore
from scoring.rules import RuleEngine, _growth_pct, _latest, _trend
from utils.source_tracker import SourceTracker
from data.base_provider import FinancialData, PriceData


# ─────────────────────────────────────────────
# Scoring Engine Tests
# ─────────────────────────────────────────────

class TestScoringEngine:

    def setup_method(self):
        self.engine = ScoringEngine()

    def _make_scores(self, overrides: dict = {}) -> list[AgentScore]:
        defaults = {
            "fundamental": 8.0,
            "financial": 7.5,
            "risk": 6.0,
            "management": 7.0,
            "valuation": 5.5,
            "technical": 6.5,
            "news": 7.0,
        }
        import config
        scores = []
        for key, weight in config.SCORING_WEIGHTS.items():
            score = overrides.get(key, defaults.get(key, 5.0))
            scores.append(AgentScore(agent_name=key, score=score, weight=weight))
        return scores

    def test_base_score_in_range(self):
        scores = self._make_scores()
        result = self.engine.compute_base_score(scores)
        assert 0.0 <= result.base_score <= 10.0

    def test_all_ten_gives_ten(self):
        scores = self._make_scores({k: 10.0 for k in ["fundamental", "financial", "risk", "management", "valuation", "technical", "news"]})
        result = self.engine.compute_base_score(scores)
        assert abs(result.base_score - 10.0) < 0.01

    def test_all_zero_gives_zero(self):
        scores = self._make_scores({k: 0.0 for k in ["fundamental", "financial", "risk", "management", "valuation", "technical", "news"]})
        result = self.engine.compute_base_score(scores)
        assert abs(result.base_score - 0.0) < 0.01

    def test_missing_agent_redistributes_weight(self):
        scores = self._make_scores()
        # Mark technical as failed
        for s in scores:
            if s.agent_name == "technical":
                s.score = None
                s.status = "failed"
        result = self.engine.compute_base_score(scores)
        assert result.base_score > 0
        assert "technical" in result.missing_agents

    def test_lead_adjustment_clamped(self):
        scores = self._make_scores()
        result = self.engine.compute_base_score(scores)
        # Try to adjust by more than max
        adjusted = self.engine.apply_lead_adjustment(result, 5.0, "test")
        import config
        assert abs(adjusted.lead_adjustment) <= config.LEAD_AGENT_MAX_ADJUSTMENT

    def test_final_score_clamped_to_10(self):
        # Base score near 10 with positive adjustment
        scores = self._make_scores({k: 10.0 for k in ["fundamental", "financial", "risk", "management", "valuation", "technical", "news"]})
        result = self.engine.compute_base_score(scores)
        adjusted = self.engine.apply_lead_adjustment(result, 2.0, "test")
        assert adjusted.final_score <= 10.0

    def test_weights_sum_to_one(self):
        import config
        total = sum(config.SCORING_WEIGHTS.values())
        assert abs(total - 1.0) < 1e-9


# ─────────────────────────────────────────────
# Rule Engine Tests
# ─────────────────────────────────────────────

class TestRuleEngine:

    def _make_series(self, values: list) -> list:
        return [{"period": f"FY{2021+i}", "value": v} for i, v in enumerate(values)]

    def test_strong_revenue_growth_green_flag(self):
        engine = RuleEngine()
        tracker = SourceTracker("TEST")
        data = FinancialData(
            ticker="TEST",
            revenue=self._make_series([1000, 1200]),  # 20% growth
            net_profit=self._make_series([100, 120]),
        )
        engine.detect_flags(data, None, tracker)
        green_titles = [f.title for f in tracker.get_green_flags()]
        assert any("Revenue" in t for t in green_titles)

    def test_revenue_decline_red_flag(self):
        engine = RuleEngine()
        tracker = SourceTracker("TEST")
        data = FinancialData(
            ticker="TEST",
            revenue=self._make_series([1000, 800]),  # -20% decline
        )
        engine.detect_flags(data, None, tracker)
        red_titles = [f.title for f in tracker.get_red_flags()]
        assert any("Revenue" in t or "Decline" in t for t in red_titles)

    def test_high_debt_equity_red_flag(self):
        engine = RuleEngine()
        tracker = SourceTracker("TEST")
        data = FinancialData(
            ticker="TEST",
            debt_to_equity=self._make_series([4.5]),  # Very high D/E
        )
        engine.detect_flags(data, None, tracker)
        red_titles = [f.title for f in tracker.get_red_flags()]
        assert any("Debt" in t for t in red_titles)

    def test_low_debt_equity_green_flag(self):
        engine = RuleEngine()
        tracker = SourceTracker("TEST")
        data = FinancialData(
            ticker="TEST",
            debt_to_equity=self._make_series([0.2]),  # Very low D/E
        )
        engine.detect_flags(data, None, tracker)
        green_titles = [f.title for f in tracker.get_green_flags()]
        assert any("Debt" in t for t in green_titles)

    def test_no_duplicate_flags(self):
        engine = RuleEngine()
        tracker = SourceTracker("TEST")
        data = FinancialData(
            ticker="TEST",
            revenue=self._make_series([1000, 1200]),
        )
        engine.detect_flags(data, None, tracker)
        engine.detect_flags(data, None, tracker)  # Run twice
        titles = [f.title for f in tracker.flags]
        assert len(titles) == len(set(titles))

    def test_growth_pct_calculation(self):
        series = [{"period": "FY24", "value": 100}, {"period": "FY25", "value": 120}]
        assert _growth_pct(series) == 20.0

    def test_growth_pct_none_when_insufficient(self):
        assert _growth_pct(None) is None
        assert _growth_pct([]) is None
        assert _growth_pct([{"period": "FY25", "value": 100}]) is None

    def test_latest_value(self):
        series = [{"period": "FY23", "value": 100}, {"period": "FY24", "value": None}, {"period": "FY25", "value": 120}]
        assert _latest(series) == 120

    def test_trend_positive(self):
        series = [{"period": f"FY{i}", "value": i * 100} for i in range(1, 5)]
        assert _trend(series) == "positive"

    def test_trend_negative(self):
        series = [{"period": f"FY{i}", "value": (5 - i) * 100} for i in range(1, 5)]
        assert _trend(series) == "negative"


# ─────────────────────────────────────────────
# Source Tracker Tests
# ─────────────────────────────────────────────

class TestSourceTracker:

    def test_add_and_retrieve_flags(self):
        from utils.source_tracker import Flag
        tracker = SourceTracker("TEST")
        tracker.add_flag(Flag("green", "Strong Growth", "Revenue up 20%"))
        tracker.add_flag(Flag("red", "High Debt", "D/E above 3x"))
        assert len(tracker.get_green_flags()) == 1
        assert len(tracker.get_red_flags()) == 1

    def test_duplicate_flag_prevention(self):
        from utils.source_tracker import Flag
        tracker = SourceTracker("TEST")
        tracker.add_flag(Flag("green", "Strong Growth", "Revenue up 20%"))
        tracker.add_flag(Flag("green", "Strong Growth", "Revenue up 20%"))  # Duplicate
        assert len(tracker.flags) == 1

    def test_evidence_by_agent(self):
        from utils.source_tracker import Evidence
        tracker = SourceTracker("TEST")
        tracker.add_evidence(Evidence("Revenue increased", agent_name="fundamental"))
        tracker.add_evidence(Evidence("Price above MA50", agent_name="technical"))
        fundamental_ev = tracker.get_evidence_by_agent("fundamental")
        assert len(fundamental_ev) == 1
        assert fundamental_ev[0].agent_name == "fundamental"
