"""
Management / Commentary Agent.
Searches for and analyzes management commentary, investor presentations, and earnings calls.
"""
from agents.base_agent import BaseAgent
from data.base_provider import CompanyInfo
from services.web_research_service import WebResearchService
from utils.prompts import MANAGEMENT_COMMENTARY_PROMPT
from utils.source_tracker import SourceTracker, Evidence
from loguru import logger


class ManagementAgent(BaseAgent):
    AGENT_NAME = "management"

    def __init__(self):
        super().__init__()
        self._research_service = WebResearchService()

    def run(self, company: CompanyInfo, tracker: SourceTracker) -> dict:
        logger.info(f"[ManagementAgent] Analyzing management for {company.nse_ticker}")

        web_results = self._research_service.search_management_commentary(
            company.nse_ticker, company.company_name
        )
        commentary_text = self._research_service.format_web_results_for_llm(web_results)

        prompt = MANAGEMENT_COMMENTARY_PROMPT.format(
            company_name=company.company_name,
            nse_ticker=company.nse_ticker,
            sector=company.sector or "Unknown",
            commentary_data=commentary_text,
        )

        result = self._call_llm(prompt)
        if result is None:
            result = {
                "score": 5.0,
                "status": "completed_limited",
                "score_reasoning": "LLM unavailable. Management commentary could not be analyzed.",
                "positive_signals": [],
                "warning_signals": [],
                "key_message": "Management commentary analysis unavailable at this time.",
                "guidance_summary": "Data unavailable",
                "concerns": [],
            }
        else:
            result["status"] = "completed"

        for r in web_results[:2]:
            tracker.add_evidence(Evidence(
                claim="Management commentary source",
                value="Management/investor relations content",
                source_name=r.get("source", "Web"),
                source_url=r.get("url", ""),
                publication_date=r.get("published_date", ""),
                evidence_text=r.get("content", "")[:300],
                confidence=0.70,
                agent_name=self.AGENT_NAME,
                document_type="web_research",
            ))

        logger.info(f"[ManagementAgent] Score: {result.get('score', 'N/A')}")
        return result
