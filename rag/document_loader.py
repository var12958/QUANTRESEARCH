"""
RAG Document Loader — Phase 6 implementation.
Handles PDF, text, and HTML extraction from company documents.
"""
from __future__ import annotations
from pathlib import Path
from typing import Optional
from loguru import logger


class DocumentLoader:
    """
    Loads and extracts text from company documents.
    Supports: PDF, TXT, HTML.
    Full implementation in Phase 6.
    """

    def load_pdf(self, path: str) -> Optional[str]:
        """Extract text from a PDF file."""
        logger.info(f"[DocumentLoader] Loading PDF: {path}")
        # Phase 6: implement with PyPDF2 or pdfplumber
        raise NotImplementedError("PDF loading will be implemented in Phase 6.")

    def load_url(self, url: str) -> Optional[str]:
        """Fetch and extract text from a URL."""
        try:
            import requests
            from bs4 import BeautifulSoup
            resp = requests.get(url, timeout=15)
            soup = BeautifulSoup(resp.text, "html.parser")
            return soup.get_text(separator="\n", strip=True)[:50000]
        except Exception as e:
            logger.error(f"[DocumentLoader] URL load error: {e}")
            return None

    def load_text(self, path: str) -> Optional[str]:
        """Load plain text file."""
        try:
            return Path(path).read_text(encoding="utf-8")
        except Exception as e:
            logger.error(f"[DocumentLoader] Text load error: {e}")
            return None
