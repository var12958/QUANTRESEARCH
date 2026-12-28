"""Research Manager for specialist routing, synthesis and verification."""

from __future__ import annotations
import traceback
import re
from datetime import datetime
from typing import TypedDict, Optional, Any

from loguru import logger

import config
from agents.company_agent import CompanyAgent
from agents.fundamental_agent import FundamentalAgent
from agents.financial_agent import FinancialAgent
from agents.news_agent import NewsAgent
from agents.management_agent import ManagementAgent
from agents.risk_agent import RiskAgent
from agents.valuation_agent import ValuationAgent
from agents.technical_agent import TechnicalAgent
from agents.lead_agent import LeadAgent
from agents.validation_agent import ValidationAgent
from agents.quantitative_agent import QuantRequest, QuantitativePredictionAgent
from agents.industry_agent import IndustryAgent
from scoring.scoring_engine import ScoringEngine
from scoring.rules import RuleEngine
from scoring.ml_risk_model import MLRiskModel
from services.financial_service import FinancialService
from services.market_service import MarketService
from utils.source_tracker import SourceTracker
from config import get_score_band


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline State
# ─────────────────────────────────────────────────────────────────────────────

class ResearchState(TypedDict, total=False):
    """Shared state passed through the research pipeline."""
    user_input: str
    company_info: Optional[Any]          # CompanyInfo
    agent_results: dict                  # {agent_name: result_dict}
    scoring_result: Optional[Any]        # ScoringResult
    lead_result: Optional[Any]           # Lead agent output dict
    validation_result: Optional[Any]     # Validation output
    tracker: Optional[Any]              # SourceTracker
    ml_result: Optional[Any]            # MLScoringResult
    final_output: Optional[dict]
    error: Optional[str]
    started_at: str
    status: str                          # "running" | "completed" | "failed"


# ─────────────────────────────────────────────────────────────────────────────
# Node functions
# ─────────────────────────────────────────────────────────────────────────────

def _safe_run(agent_name: str, fn, *args, **kwargs) -> dict:
    """Run an agent function safely, returning error result on failure."""
    try:
        return fn(*args, **kwargs)
    except Exception as e:
        logger.error(f"[{agent_name}] FAILED: {e}\n{traceback.format_exc()}")
        return {
            "score": None,
            "status": "failed",
            "score_reasoning": f"Agent failed: {str(e)[:200]}",
            "error": str(e),
            "strengths": [],
            "concerns": [f"Agent '{agent_name}' encountered an error. Data excluded from analysis."],
        }


class ResearchPipeline:
    """
    Full multi-agent research pipeline.
    Runs agents in optimal order, handles failures gracefully,
    and produces a validated final research output.
    """

    def __init__(self):
        # Instantiate all agents and services once
        self.company_agent = CompanyAgent()
        self.fundamental_agent = FundamentalAgent()
        self.financial_agent = FinancialAgent()
        self.news_agent = NewsAgent()
        self.management_agent = ManagementAgent()
        self.risk_agent = RiskAgent()
        self.valuation_agent = ValuationAgent()
        self.technical_agent = TechnicalAgent()
        self.industry_agent = IndustryAgent()
        self.lead_agent = LeadAgent()
        self.validation_agent = ValidationAgent()
        self.scoring_engine = ScoringEngine()
        self.rule_engine = RuleEngine()
        self.ml_model = MLRiskModel()
        self.financial_service = FinancialService()
        self.market_service = MarketService()

    @staticmethod
    def run_quantitative(request: QuantRequest) -> dict:
        result = _safe_run("quantitative", QuantitativePredictionAgent().run, request)
        if result["status"] == "completed":
            verification = _safe_run("quantitative_verification", ValidationAgent.verify_quantitative, result)
            if verification.get("status") == "failed":
                return verification
            result["verification"] = verification
            if result["verification"]["issues"]:
                result["status"] = "failed"
                result["error"] = " ".join(result["verification"]["issues"])
        return result

    @staticmethod
    def route(query: str) -> set[str]:
        terms = {
            "fundamental": r"fundamentals?|earnings|growth",
            "financial": r"financial|balance sheet|cash flow|debt",
            "news": r"news|sentiment",
            "management": r"management|governance|board",
            "industry": r"industry|sector|competitors?|peers?",
            "risk": r"risk|volatility",
            "valuation": r"valuation|multiples?|fair value",
            "technical": r"technical|moving average|rsi",
            "quantitative": r"predict(?:ion)?|forecast|backtest|quantitative",
        }
        return {name for name, pattern in terms.items() if re.search(rf"\b(?:{pattern})\b", query, re.I)}

    def run(self, user_input: str, progress_callback=None, *,
            research_query: str = "", quant_request: QuantRequest | None = None) -> dict:
        """
        Execute the full research pipeline for a company.

        Parameters
        ----------
        user_input        : Company name or NSE ticker from the user.
        progress_callback : Optional callable(step_name, pct) for UI progress updates.

        Returns
        -------
        Fully validated research output dict.
        """
        started_at = datetime.now().isoformat()
        tracker = SourceTracker()

        def _progress(step: str, pct: int):
            logger.info(f"Pipeline progress [{pct}%]: {step}")
            if progress_callback:
                try:
                    progress_callback(step, pct)
                except Exception:
                    pass

        # ── Step 1: Company Identification ────────────────────────────────────
        _progress("Identifying company...", 5)
        try:
            company_info = self.company_agent.run(user_input, validate_market=True)
            tracker.company_ticker = company_info.nse_ticker
        except Exception as e:
            logger.error(f"Company identification failed: {e}")
            return self._fatal_error(user_input, f"Could not identify company: {e}", started_at)

        if company_info.confidence < 0.3:
            return self._fatal_error(
                user_input,
                f"Could not confidently identify '{user_input}' as an Indian listed company.",
                started_at,
                company_info=company_info,
            )

        agents = {
            "fundamental": self.fundamental_agent, "financial": self.financial_agent,
            "news": self.news_agent, "management": self.management_agent, "risk": self.risk_agent,
            "valuation": self.valuation_agent, "technical": self.technical_agent,
            "industry": self.industry_agent,
        }
        route = self.route(research_query)
        selected = route or set(agents) - {"industry"}
        agent_results = {}
        for position, (name, agent) in enumerate(agents.items()):
            if name in selected:
                _progress(f"Running {name} analysis", 15 + position * 9)
                agent_results[name] = _safe_run(name, agent.run, company_info, tracker)
        quantitative = None
        if quant_request is not None or "quantitative" in selected:
            if quant_request is None:
                from datetime import date, timedelta
                ticker = company_info.nse_ticker
                if "." not in ticker:
                    ticker += ".NS"
                end = date.today()
                quant_request = QuantRequest(ticker, str(end - timedelta(days=5*365)), str(end), "^NSEI")
            quantitative = self.run_quantitative(quant_request)

        # ── Step 3: Rule Engine ───────────────────────────────────────────────
        _progress("Detecting green and red flags...", 84)
        try:
            financial_data = self.financial_service.get_annual_financials(company_info.nse_ticker)
            price_data = self.market_service.get_price_data(company_info.nse_ticker)
            self.rule_engine.detect_flags(financial_data, price_data, tracker)
        except Exception as e:
            logger.error(f"Rule engine error: {e}")

        # ── Step 4: ML Scoring ────────────────────────────────────────────────
        _progress("Running ML financial quality assessment...", 87)
        try:
            ml_result = self.ml_model.score(financial_data, price_data)
        except Exception as e:
            logger.error(f"ML model error: {e}")
            ml_result = None

        # ── Step 5: Hybrid Scoring Engine ─────────────────────────────────────
        _progress("Computing overall score...", 90)
        agent_score_objects = self.scoring_engine.build_agent_scores(agent_results)

        # ── [AGGREGATOR] Log every per-agent score ────────────────────────────
        logger.info("[AGGREGATOR] Per-agent scores:")
        for s in agent_score_objects:
            logger.info(
                f"  [AGGREGATOR] {s.agent_name:12s} score={s.score}  "
                f"weight={s.weight:.0%}  status={s.status}  "
                f"available={s.is_available}"
            )

        scoring_result = self.scoring_engine.compute_base_score(agent_score_objects)
        logger.info(
            f"[SCORING] Base score: {scoring_result.base_score}  "
            f"Label: {scoring_result.score_label}  "
            f"Weight coverage: {scoring_result.available_weight:.0%}  "
            f"Missing agents: {scoring_result.missing_agents}"
        )

        # ── Step 6: Lead Agent ────────────────────────────────────────────────
        _progress("Lead Agent synthesizing final report...", 93)
        lead_result = _safe_run(
            "lead_agent", self.lead_agent.run,
            company_info, scoring_result, agent_results, tracker, research_query=research_query
        )

        # Apply lead adjustment
        adjustment = float(lead_result.get("score_adjustment", 0.0))
        reasoning = lead_result.get("adjustment_reasoning", "")
        scoring_result = self.scoring_engine.apply_lead_adjustment(
            scoring_result, adjustment, reasoning
        )
        logger.info(
            f"[SCORING] Lead adjustment: {adjustment:+.2f}  "
            f"Final score: {scoring_result.final_score}  "
            f"Final label: {scoring_result.score_label}"
        )


        # ── Step 7: Assemble Final Output ─────────────────────────────────────
        _progress("Assembling final research report...", 96)
        final_output = self._assemble_output(
            company_info=company_info,
            agent_results=agent_results,
            scoring_result=scoring_result,
            lead_result=lead_result,
            tracker=tracker,
            ml_result=ml_result,
            started_at=started_at,
        )

        # ── Step 8: Validation ────────────────────────────────────────────────
        _progress("Validating research output...", 98)
        if quantitative is not None:
            final_output["quantitative"] = {
                key: quantitative[key] for key in
                ("status", "error", "forecast", "models", "source", "verification")
                if key in quantitative
            }
        final_output["agent_execution"] = {name: result.get("status") for name, result in agent_results.items()}
        validation = self.validation_agent.validate(final_output)
        final_output = validation["validated_output"]
        final_output["validation"] = {
            "passed": validation["validation_passed"],
            "issues": validation["issues_found"],
            "corrections": validation["corrections_made"],
        }

        _progress("Research complete!", 100)
        logger.info(
            f"[FINAL] {company_info.nse_ticker} | "
            f"Score: {final_output['final_score']}/10 | "
            f"Prediction: {final_output['score_label']} | "
            f"Confidence: {final_output.get('research_confidence', 0)}%"
        )
        return final_output

    def _assemble_output(
        self, company_info, agent_results, scoring_result,
        lead_result, tracker, ml_result, started_at
    ) -> dict:
        """Combine all outputs into the final research dict."""
        band = get_score_band(scoring_result.final_score)
        completed_at = datetime.now().isoformat()

        return {
            # Company
            "company_name": company_info.company_name,
            "nse_ticker": company_info.nse_ticker,
            "bse_code": company_info.bse_code,
            "sector": company_info.sector,
            "industry": company_info.industry,
            "company_description": company_info.description,

            # Scores
            "final_score": scoring_result.final_score,
            "base_score": scoring_result.base_score,
            "score_label": scoring_result.score_label,
            "score_emoji": scoring_result.score_emoji,
            "lead_adjustment": scoring_result.lead_adjustment,
            "research_confidence": lead_result.get("research_confidence", 0),

            # Per-agent scores
            "agent_scores": {
                s.agent_name: {
                    "score": s.score,
                    "weight": s.weight,
                    "status": s.status,
                    "reasoning": s.score_reasoning,
                }
                for s in scoring_result.agent_scores
            },
            "agent_scores_detail": agent_results,

            # Lead agent narrative
            "investment_summary": lead_result.get("investment_summary", ""),
            "key_strengths": lead_result.get("key_strengths", []),
            "key_concerns": lead_result.get("key_concerns", []),
            "data_quality_notes": lead_result.get("data_quality_notes", ""),
            "adjustment_reasoning": lead_result.get("adjustment_reasoning", ""),

            # Flags
            "green_flags": [f.to_dict() for f in tracker.get_green_flags()],
            "red_flags": [f.to_dict() for f in tracker.get_red_flags()],

            # Evidence
            "evidence": [e.to_dict() for e in tracker.evidence_list],

            # ML
            "ml_result": ml_result.to_dict() if ml_result else None,

            # Missing data
            "missing_agents": scoring_result.missing_agents,
            "scoring_notes": scoring_result.scoring_notes,

            # News detail
            "news_items": agent_results.get("news", {}).get("news_items", []),
            "latest_news_date": agent_results.get("news", {}).get("latest_news_date", "N/A"),

            # Disclaimer
            "disclaimer": config.DISCLAIMER,

            # Timestamps
            "research_started_at": started_at,
            "research_completed_at": completed_at,
            "status": "completed",
        }

    def _fatal_error(self, user_input: str, message: str, started_at: str, company_info=None) -> dict:
        """Return a structured error response when the pipeline cannot proceed."""
        return {
            "company_name": company_info.company_name if company_info else user_input,
            "nse_ticker": company_info.nse_ticker if company_info else "UNKNOWN",
            "sector": None,
            "final_score": None,
            "score_label": "Error",
            "score_emoji": "⚠️",
            "research_confidence": 0,
            "investment_summary": message,
            "key_strengths": [],
            "key_concerns": [],
            "green_flags": [],
            "red_flags": [],
            "evidence": [],
            "news_items": [],
            "ml_result": None,
            "missing_agents": list(config.SCORING_WEIGHTS.keys()),
            "disclaimer": config.DISCLAIMER,
            "research_started_at": started_at,
            "research_completed_at": datetime.now().isoformat(),
            "status": "failed",
            "error": message,
        }
