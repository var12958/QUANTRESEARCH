"""
Hybrid scoring engine.
Combines per-agent scores using configurable weights from config.py.
The Lead Agent can then adjust the base score by a small amount.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional

from loguru import logger

import config
from config import get_score_band, SCORING_WEIGHTS, LEAD_AGENT_MAX_ADJUSTMENT


@dataclass
class AgentScore:
    """Score from a single specialized agent."""
    agent_name: str
    score: Optional[float]          # None means agent failed / data unavailable
    weight: float
    score_reasoning: str = ""
    status: str = "completed"       # completed | failed | skipped

    @property
    def is_available(self) -> bool:
        """True if this agent produced a usable score.

        Accepts any status that starts with 'completed' (e.g. 'completed',
        'completed_rule_based', 'completed_limited') so rule-based fallback
        results are correctly included in the weighted average.
        """
        return self.score is not None and self.status.startswith("completed")

    @property
    def weighted_contribution(self) -> float:
        return (self.score or 0.0) * self.weight if self.is_available else 0.0


@dataclass
class ScoringResult:
    """Final scoring result from the hybrid engine."""
    base_score: float
    final_score: float
    lead_adjustment: float
    score_label: str
    score_emoji: str
    agent_scores: list[AgentScore] = field(default_factory=list)
    available_weight: float = 1.0     # Sum of weights for available agents
    missing_agents: list[str] = field(default_factory=list)
    scoring_notes: str = ""

    def to_dict(self) -> dict:
        return {
            "base_score": round(self.base_score, 2),
            "final_score": round(self.final_score, 2),
            "lead_adjustment": round(self.lead_adjustment, 2),
            "score_label": self.score_label,
            "score_emoji": self.score_emoji,
            "available_weight": round(self.available_weight, 3),
            "missing_agents": self.missing_agents,
            "scoring_notes": self.scoring_notes,
            "agent_scores": [
                {
                    "agent": s.agent_name,
                    "score": s.score,
                    "weight": s.weight,
                    "status": s.status,
                    "reasoning": s.score_reasoning,
                }
                for s in self.agent_scores
            ],
        }


class ScoringEngine:
    """
    Computes the overall investment research score.

    Design:
    - Individual agent scores are weighted per config.SCORING_WEIGHTS.
    - If an agent is unavailable, its weight is redistributed to available agents.
    - The Lead Agent can adjust the base score by ±LEAD_AGENT_MAX_ADJUSTMENT.
    - Final score is clamped to [0, 10].
    """

    def compute_base_score(self, agent_scores: list[AgentScore]) -> ScoringResult:
        """
        Compute the weighted base score from all agent scores.
        Handles missing agents by redistributing weights.
        """
        available = [s for s in agent_scores if s.is_available]
        missing = [s for s in agent_scores if not s.is_available]

        missing_names = [s.agent_name for s in missing]
        available_weight = sum(s.weight for s in available)

        if available_weight == 0:
            logger.error("No agent scores available — returning 5.0 neutral score.")
            band = get_score_band(5.0)
            return ScoringResult(
                base_score=5.0,
                final_score=5.0,
                lead_adjustment=0.0,
                score_label="Neutral (Insufficient Data)",
                score_emoji="⚪",
                agent_scores=agent_scores,
                available_weight=0.0,
                missing_agents=missing_names,
                scoring_notes="No agent data available. Score is not meaningful.",
            )

        # Normalize weights so available agents sum to 1.0
        normalized_scores = []
        weighted_sum = 0.0
        for s in available:
            normalized_weight = s.weight / available_weight
            normalized_scores.append((s.agent_name, s.score, normalized_weight))
            weighted_sum += s.score * normalized_weight

        base_score = round(min(max(weighted_sum, 0.0), 10.0), 2)

        notes = []
        if missing_names:
            notes.append(
                f"Missing agent data: {', '.join(missing_names)}. "
                f"Weights redistributed among available agents ({available_weight:.0%} coverage)."
            )

        band = get_score_band(base_score)
        logger.info(
            f"Base score: {base_score} | {band['label']} | "
            f"Weight coverage: {available_weight:.1%} | Missing: {missing_names}"
        )

        return ScoringResult(
            base_score=base_score,
            final_score=base_score,   # Lead agent will update this
            lead_adjustment=0.0,
            score_label=band["label"],
            score_emoji=band["emoji"],
            agent_scores=agent_scores,
            available_weight=available_weight,
            missing_agents=missing_names,
            scoring_notes=" ".join(notes),
        )

    def apply_lead_adjustment(
        self,
        result: ScoringResult,
        adjustment: float,
        reasoning: str = "",
    ) -> ScoringResult:
        """
        Apply Lead Agent's score adjustment.
        Adjustment is clamped to ±LEAD_AGENT_MAX_ADJUSTMENT.
        """
        clamped = max(
            -LEAD_AGENT_MAX_ADJUSTMENT,
            min(LEAD_AGENT_MAX_ADJUSTMENT, adjustment),
        )
        final = round(min(max(result.base_score + clamped, 0.0), 10.0), 2)
        band = get_score_band(final)

        result.lead_adjustment = clamped
        result.final_score = final
        result.score_label = band["label"]
        result.score_emoji = band["emoji"]

        if reasoning:
            result.scoring_notes += f" Lead adjustment: {clamped:+.1f} — {reasoning}"

        logger.info(
            f"Lead adjustment: {clamped:+.1f} | Final score: {final} | {band['label']}"
        )
        return result

    def build_agent_scores(self, agent_results: dict) -> list[AgentScore]:
        """
        Build AgentScore list from raw agent result dictionaries.

        agent_results format:
        {
            "fundamental": {"score": 7.5, "score_reasoning": "...", "status": "completed"},
            "financial": {"score": None, "status": "failed"},
            ...
        }
        """
        weight_map = SCORING_WEIGHTS  # from config
        scores = []

        for agent_key, weight in weight_map.items():
            result = agent_results.get(agent_key, {})
            raw_score = result.get("score")
            status = result.get("status", "skipped" if not result else "completed")

            if raw_score is not None:
                try:
                    raw_score = float(raw_score)
                    raw_score = min(max(raw_score, 0.0), 10.0)
                except (ValueError, TypeError):
                    raw_score = None
                    status = "failed"

            scores.append(AgentScore(
                agent_name=agent_key,
                score=raw_score,
                weight=weight,
                score_reasoning=result.get("score_reasoning", ""),
                status=status if raw_score is not None else "failed",
            ))

        return scores
