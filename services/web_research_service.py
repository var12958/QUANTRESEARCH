"""
Web research service — fetches management commentary, filings, etc.
"""
from data.web_research_provider import CompositeWebResearchProvider
from loguru import logger


class WebResearchService:
    def __init__(self):
        self._provider = CompositeWebResearchProvider()

    def search_management_commentary(self, ticker: str, company_name: str) -> list[dict]:
        queries = [
            f"{company_name} latest management commentary investor presentation",
            f"{ticker} NSE earnings call management outlook",
            f"{company_name} annual report management discussion corporate governance board",
        ]
        results = []
        seen: set[str] = set()
        for q in queries:
            for r in self._provider.search(q, max_results=3):
                if r.get("url") not in seen:
                    seen.add(r.get("url", ""))
                    results.append(r)
        logger.info(f"WebResearchService: {len(results)} management commentary results")
        return results[:9]

    def format_web_results_for_llm(self, results: list[dict]) -> str:
        if not results:
            return "No web research results found."
        lines = []
        for i, r in enumerate(results, 1):
            lines.append(f"[{i}] {r.get('title', 'No title')}")
            lines.append(f"    Source: {r.get('source', r.get('url', ''))}")
            lines.append(f"    Date: {r.get('published_date', 'Unknown')}")
            lines.append(f"    Content: {r.get('content', '')[:400]}")
            lines.append(f"    URL: {r.get('url', '')}")
            lines.append("")
        return "\n".join(lines)
