"""
Base class for all LLM-powered research agents.
Provides common LLM initialization, JSON parsing, and error handling.
"""

from __future__ import annotations
import json
import re
from typing import Optional, Any

from loguru import logger

import config

try:
    from langchain_google_genai import ChatGoogleGenerativeAI
    _GEMINI_AVAILABLE = bool(config.GOOGLE_API_KEY)
except ImportError:
    _GEMINI_AVAILABLE = False


def _extract_json(text: str) -> Optional[dict]:
    """Extract JSON from LLM response, handling markdown code blocks."""
    match = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", text)
    if match:
        text = match.group(1)
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]+\}", text)
        if match:
            try:
                return json.loads(match.group(0))
            except Exception:
                return None
    return None


class BaseAgent:
    """
    Abstract base for all research agents.
    Provides LLM access, JSON parsing, and standard error result.
    """

    AGENT_NAME: str = "base_agent"
    DEFAULT_SCORE: float = 5.0      # Neutral score when agent fails

    def __init__(self):
        self._llm = None
        if _GEMINI_AVAILABLE:
            try:
                self._llm = ChatGoogleGenerativeAI(
                    model=config.GEMINI_MODEL,
                    google_api_key=config.GOOGLE_API_KEY,
                    temperature=config.GEMINI_TEMPERATURE,
                )
            except Exception as e:
                logger.error(f"[{self.AGENT_NAME}] LLM init failed: {e}")

    def _call_llm(self, prompt: str) -> Optional[dict]:
        """Call LLM and parse JSON response."""
        if config.OLLAMA_MODEL:
            try:
                import requests
                response = requests.post(
                    f"{config.OLLAMA_BASE_URL.rstrip('/')}/api/generate",
                    json={"model": config.OLLAMA_MODEL, "prompt": prompt, "stream": False,
                          "format": "json", "options": {"temperature": 0}},
                    timeout=(3, 120),
                )
                response.raise_for_status()
                result = _extract_json(response.json()["response"])
                if isinstance(result, dict):
                    return result
            except (requests.RequestException, KeyError, ValueError) as exc:
                logger.warning("[{}] Ollama generation failed: {}", self.AGENT_NAME, type(exc).__name__)
        if not self._llm:
            logger.warning(f"[{self.AGENT_NAME}] LLM unavailable.")
            return None
        try:
            response = self._llm.invoke(prompt)
            content = response.content if hasattr(response, "content") else str(response)
            result = _extract_json(content)
            if result is None:
                logger.warning(f"[{self.AGENT_NAME}] Could not parse LLM JSON. Response: {content[:200]}")
            return result
        except Exception as e:
            logger.error(f"[{self.AGENT_NAME}] LLM call error: {e}")
            return None

    def _error_result(self, reason: str) -> dict:
        """Return a standardized error result.

        score is None (not DEFAULT_SCORE) so the scoring engine excludes this
        agent entirely and redistributes its weight to available agents.
        Returning 5.0 here was incorrectly dragging every result toward Neutral.
        """
        return {
            "score": None,         # None = excluded from weighted average
            "status": "failed",
            "score_reasoning": f"Agent failed: {reason}",
            "error": reason,
            "strengths": [],
            "concerns": [f"Data unavailable: {reason}"],
        }
