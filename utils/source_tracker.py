"""
Evidence and source tracking system.
Every important factual claim must be traceable to an Evidence object.
Agents must NEVER fabricate sources.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional
import pytz


IST = pytz.timezone("Asia/Kolkata")


def _now_ist() -> str:
    """Return current IST datetime as ISO string."""
    return datetime.now(IST).isoformat()


@dataclass
class Evidence:
    """
    A verifiable piece of evidence supporting an analytical claim.

    Attributes
    ----------
    claim       : Short description of what is being asserted.
    value       : The specific data value (e.g. "₹1,20,000 Cr").
    source_name : Human-readable source name (e.g. "NSE Filing Q2 FY25").
    source_url  : Direct URL to the source.
    publication_date : When the source was published (ISO date string).
    retrieved_date   : When data was retrieved by the agent (auto-filled).
    evidence_text    : Verbatim or paraphrased text supporting the claim.
    confidence       : Agent's confidence in this evidence (0.0–1.0).
    agent_name       : Which agent generated this evidence.
    document_type    : e.g. "annual_report", "news", "api_response".
    """
    claim: str
    value: str = ""
    source_name: str = "Unknown"
    source_url: str = ""
    publication_date: str = ""
    retrieved_date: str = field(default_factory=_now_ist)
    evidence_text: str = ""
    confidence: float = 1.0
    agent_name: str = ""
    document_type: str = "unknown"

    def to_dict(self) -> dict:
        return {
            "claim": self.claim,
            "value": self.value,
            "source_name": self.source_name,
            "source_url": self.source_url,
            "publication_date": self.publication_date,
            "retrieved_date": self.retrieved_date,
            "evidence_text": self.evidence_text,
            "confidence": self.confidence,
            "agent_name": self.agent_name,
            "document_type": self.document_type,
        }

    @classmethod
    def unavailable(cls, claim: str, agent_name: str = "") -> "Evidence":
        """Return a placeholder Evidence indicating data is unavailable."""
        return cls(
            claim=claim,
            value="Data unavailable",
            source_name="N/A",
            source_url="",
            confidence=0.0,
            agent_name=agent_name,
            evidence_text="Data could not be retrieved or verified.",
        )


@dataclass
class Flag:
    """
    A green (positive) or red (concerning) flag detected by an agent.

    Attributes
    ----------
    flag_type   : "green" or "red"
    title       : Short flag title.
    reason      : Detailed explanation in beginner-friendly language.
    evidence    : Supporting evidence text.
    source      : Source name.
    source_url  : Source URL.
    confidence  : Confidence that this flag is genuine (0.0–1.0).
    agent_name  : Which agent detected this flag.
    importance  : "high" | "medium" | "low"
    detected_at : Timestamp of detection.
    """
    flag_type: str          # "green" | "red"
    title: str
    reason: str
    evidence: str = ""
    source: str = ""
    source_url: str = ""
    confidence: float = 0.8
    agent_name: str = ""
    importance: str = "medium"   # "high" | "medium" | "low"
    detected_at: str = field(default_factory=_now_ist)

    def to_dict(self) -> dict:
        return {
            "flag_type": self.flag_type,
            "title": self.title,
            "reason": self.reason,
            "evidence": self.evidence,
            "source": self.source,
            "source_url": self.source_url,
            "confidence": self.confidence,
            "agent_name": self.agent_name,
            "importance": self.importance,
            "detected_at": self.detected_at,
        }


class SourceTracker:
    """
    Maintains a registry of all evidence and flags gathered during a research run.
    Pass a single SourceTracker instance through the entire agent pipeline.
    """

    def __init__(self, company_ticker: str = ""):
        self.company_ticker = company_ticker
        self.evidence_list: list[Evidence] = []
        self.flags: list[Flag] = []
        self.run_start: str = _now_ist()

    def add_evidence(self, evidence: Evidence) -> None:
        self.evidence_list.append(evidence)

    def add_flag(self, flag: Flag) -> None:
        # Deduplicate: skip if identical title already exists
        existing_titles = {f.title.lower() for f in self.flags}
        if flag.title.lower() not in existing_titles:
            self.flags.append(flag)

    def get_green_flags(self) -> list[Flag]:
        return [f for f in self.flags if f.flag_type == "green"]

    def get_red_flags(self) -> list[Flag]:
        return [f for f in self.flags if f.flag_type == "red"]

    def get_evidence_by_agent(self, agent_name: str) -> list[Evidence]:
        return [e for e in self.evidence_list if e.agent_name == agent_name]

    def summary(self) -> dict:
        return {
            "company_ticker": self.company_ticker,
            "run_start": self.run_start,
            "total_evidence": len(self.evidence_list),
            "green_flags": len(self.get_green_flags()),
            "red_flags": len(self.get_red_flags()),
        }

    def to_dict(self) -> dict:
        return {
            "company_ticker": self.company_ticker,
            "run_start": self.run_start,
            "evidence": [e.to_dict() for e in self.evidence_list],
            "flags": [f.to_dict() for f in self.flags],
        }
