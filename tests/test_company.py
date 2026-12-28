"""
Tests for company identification service.
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest
from services.company_service import _normalize_input, _check_known_ticker, _extract_json


class TestCompanyHelpers:

    def test_normalize_input(self):
        assert _normalize_input("  reliance  ") == "RELIANCE"
        assert _normalize_input("tcs.") == "TCS"
        assert _normalize_input("HDFC Bank") == "HDFC BANK"

    def test_known_ticker_correction(self):
        assert _check_known_ticker("INFOSYS") == "INFY"
        assert _check_known_ticker("SBI") == "SBIN"
        assert _check_known_ticker("HUL") == "HINDUNILVR"
        assert _check_known_ticker("UNKNOWN_COMPANY_XYZ") is None

    def test_extract_json_clean(self):
        text = '{"company_name": "TCS", "nse_ticker": "TCS", "confidence": 0.95}'
        result = _extract_json(text)
        assert result is not None
        assert result["nse_ticker"] == "TCS"

    def test_extract_json_markdown(self):
        text = '```json\n{"company_name": "Reliance", "nse_ticker": "RELIANCE"}\n```'
        result = _extract_json(text)
        assert result is not None
        assert result["nse_ticker"] == "RELIANCE"

    def test_extract_json_invalid(self):
        result = _extract_json("This is not JSON at all.")
        assert result is None


class TestCompanyInfo:

    def test_is_confirmed_high_confidence(self):
        from data.base_provider import CompanyInfo
        info = CompanyInfo(company_name="TCS", nse_ticker="TCS", confidence=0.95)
        assert info.is_confirmed()

    def test_is_confirmed_low_confidence(self):
        from data.base_provider import CompanyInfo
        info = CompanyInfo(company_name="Unknown", nse_ticker="UNK", confidence=0.3)
        assert not info.is_confirmed()

    def test_to_dict(self):
        from data.base_provider import CompanyInfo
        info = CompanyInfo(
            company_name="TCS",
            nse_ticker="TCS",
            bse_code="532540",
            sector="IT",
            confidence=0.95,
        )
        d = info.to_dict()
        assert d["nse_ticker"] == "TCS"
        assert d["sector"] == "IT"
        assert "confidence" in d
