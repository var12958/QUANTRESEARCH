from data.base_provider import CompanyInfo
from data.web_research_provider import CompositeWebResearchProvider
from utils.source_tracker import Evidence, SourceTracker


class IndustryAgent:
    def run(self, company: CompanyInfo, tracker: SourceTracker) -> dict:
        results = CompositeWebResearchProvider().search(
            f"{company.company_name} {company.sector or ''} industry competitors listed peers",
            max_results=5,
        )
        snippets = []
        for result in results:
            url = result.get("url", "")
            text = result.get("content", "")
            if url.startswith(("https://", "http://")) and text:
                claim = result.get("title") or "Industry research result"
                tracker.add_evidence(Evidence(claim, source_name="Web search", source_url=url,
                                              evidence_text=text, agent_name="industry"))
                snippets.append(claim)
        return {"status": "completed" if snippets else "unavailable", "score": None,
                "evidence_summary": " | ".join(snippets)}

