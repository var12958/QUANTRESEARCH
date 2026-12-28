"""
Company Identification Agent.
First agent in the pipeline — identifies the company and validates the ticker.
"""

from __future__ import annotations
from loguru import logger

from data.base_provider import CompanyInfo
from services.company_service import CompanyService


class CompanyAgent:
    """
    Identifies an Indian company from user input.
    Uses LLM + rule-based matching + market validation.
    """

    def __init__(self):
        self._service = CompanyService()

    def run(self, user_input: str, validate_market: bool = True) -> CompanyInfo:
        """
        Identify the company and optionally validate the ticker against market data.

        Parameters
        ----------
        user_input      : Company name or NSE ticker from the user.
        validate_market : Whether to confirm ticker via yfinance.

        Returns
        -------
        CompanyInfo object with company details.
        """
        logger.info(f"[CompanyAgent] Running for input: '{user_input}'")

        company_info = self._service.identify_company(user_input)

        if validate_market and company_info.nse_ticker and company_info.confidence > 0.3:
            company_info = self._service.validate_ticker_with_market(company_info)

        if company_info.confidence >= 0.75:
            logger.info(
                f"[CompanyAgent] Identified: {company_info.company_name} "
                f"(NSE: {company_info.nse_ticker}, Confidence: {company_info.confidence:.0%})"
            )
        else:
            logger.warning(
                f"[CompanyAgent] Low confidence ({company_info.confidence:.0%}) for '{user_input}'. "
                f"Identified: {company_info.company_name}"
            )

        return company_info
