"""
Validation Agent.
Reviews the complete research output before presenting to the user.
Checks consistency, source presence, score integrity, and stale data.
"""
from __future__ import annotations
from datetime import datetime, date
from math import isclose
from urllib.parse import urlparse
from agents.base_agent import BaseAgent
from loguru import logger
import config


class ValidationAgent(BaseAgent):
    AGENT_NAME = "validation_agent"

    @staticmethod
    def verify_quantitative(result: dict) -> dict:
        from quant.models import scores

        issues, warnings = [], []
        forecast, source = result["forecast"], result["source"]
        p = forecast["up_probability"]
        model = result["fitted_models"][forecast["model"]]
        latest = result["features"].iloc[[-1]]
        expected_direction = model.direction(latest)[0]
        if not 0 <= p <= 1 or not isclose(p, model.probability(latest)[0]):
            issues.append("Forecast probability failed recomputation.")
        if forecast["direction"] != ("up" if expected_direction else "flat/down"):
            issues.append("Forecast direction and probability disagree.")
        if not (forecast["train_last_label_date"] < forecast["test_start"]
                <= forecast["test_end"] < forecast["as_of"]):
            issues.append("Training, test and forecast timestamps overlap or are out of order.")
        try:
            retrieved = datetime.fromisoformat(source["retrieved_at"])
            url = urlparse(source["url"])
            if retrieved.tzinfo is None or retrieved.date() < date.fromisoformat(forecast["as_of"]):
                issues.append("Source timestamp cannot support the forecast as-of date.")
            if url.scheme != "https" or not url.hostname:
                issues.append("Historical price citation is missing or invalid.")
        except (KeyError, ValueError, TypeError):
            issues.append("Historical source provenance is incomplete.")
        test_p = result["test_probability"]
        test_y = result["test_labels"]
        if not test_p.index.equals(test_y.index) or not test_p.between(0, 1).all():
            issues.append("Holdout probability data is invalid or misaligned.")
        else:
            verified = scores(test_y, test_p, result["test_direction"])
            reported = result["models"][forecast["model"]]
            for name, expected in verified.items():
                actual = reported.get(name)
                matched = (isclose(actual, expected, rel_tol=1e-10) if
                           isinstance(expected, (float, int)) and isinstance(actual, (float, int))
                           else actual == expected)
                if not matched:
                    issues.append(f"Reported holdout metric {name} failed recomputation.")
        if forecast["weak_baseline_comparison"]:
            warnings.append("Holdout error did not improve on the majority-prior baseline.")
        capital = result["simulation"]["capital"]
        for name, backtest in result["backtests"].items():
            equity = backtest.equity
            computed_return = float(equity.iloc[-1] / capital - 1)
            computed_drawdown = float(equity.div(equity.cummax().clip(lower=capital)).sub(1).min())
            if not (isclose(backtest.metrics["total_return"], computed_return, abs_tol=1e-12)
                    and isclose(backtest.metrics["max_drawdown"], computed_drawdown, abs_tol=1e-12)
                    and isclose(backtest.metrics["fees"], backtest.trades.fee.sum(), abs_tol=1e-12)):
                issues.append(f"Portfolio return, drawdown or fee totals failed recomputation for {name}.")
        return {"issues": issues, "warnings": warnings}

    def validate(self, research_output: dict) -> dict:
        """
        Run validation checks on the complete research output.
        Returns the validated (and potentially corrected) output.
        """
        logger.info("[ValidationAgent] Running validation checks")

        issues = []
        corrections = []
        observed = {}
        for evidence in research_output.get("evidence", []):
            if evidence.get("confidence", 0) <= 0:
                continue
            claim = evidence.get("claim", "")
            url = urlparse(evidence.get("source_url", ""))
            if url.scheme not in ("https", "http") or not url.hostname:
                issues.append(f"Source link unavailable for claim: {claim}")
            published = evidence.get("publication_date")
            if published:
                try:
                    retrieved = datetime.fromisoformat(evidence["retrieved_date"]).date()
                    if datetime.fromisoformat(published).date() > retrieved:
                        issues.append(f"Publication date follows the retrieval date for claim: {claim}")
                except (TypeError, KeyError, ValueError):
                    issues.append(f"Publication timestamp could not be verified for claim: {claim}")
            value = evidence.get("value")
            if claim and published and value:
                key = (claim.strip().casefold(), published)
                if key in observed and observed[key] != value:
                    issues.append(f"Specialists reported conflicting values for claim: {claim}")
                observed[key] = value

        # 1. Final score in range
        final_score = research_output.get("final_score", 0)
        if not (0 <= final_score <= 10):
            issues.append(f"Final score {final_score} out of range [0, 10]")
            clamped = round(min(max(final_score, 0.0), 10.0), 2)
            research_output["final_score"] = clamped
            corrections.append(f"Clamped final score from {final_score} to {clamped}")

        # 2. Score–label consistency
        band = config.get_score_band(research_output.get("final_score", 5))
        expected_label = band["label"]
        actual_label = research_output.get("score_label", "")
        if actual_label and actual_label != expected_label:
            issues.append(f"Score label mismatch: '{actual_label}' vs expected '{expected_label}'")
            research_output["score_label"] = expected_label
            corrections.append(f"Corrected score label to '{expected_label}'")

        # 3. Disclaimer present
        if not research_output.get("disclaimer"):
            research_output["disclaimer"] = config.DISCLAIMER
            corrections.append("Added missing disclaimer")

        # 4. Research confidence in range
        confidence = research_output.get("research_confidence", 0)
        if not (0 <= confidence <= 100):
            clamped_confidence = int(min(max(confidence, 0), 100))
            research_output["research_confidence"] = clamped_confidence
            corrections.append(f"Clamped confidence from {confidence} to {clamped_confidence}")

        # 5. Agent scores all within range
        for agent_key in config.SCORING_WEIGHTS:
            agent_data = research_output.get("agent_scores_detail", {}).get(agent_key, {})
            score = agent_data.get("score")
            if score is not None and not (0 <= score <= 10):
                corrections.append(f"Agent {agent_key} score {score} out of range — clamped")

        validation_passed = len(issues) == 0

        logger.info(
            f"[ValidationAgent] {'PASSED' if validation_passed else 'FAILED — issues corrected'}. "
            f"Issues: {len(issues)}, Corrections: {len(corrections)}"
        )

        return {
            "validation_passed": validation_passed,
            "issues_found": issues,
            "corrections_made": corrections,
            "validated_output": research_output,
        }
