"""
SQLAlchemy ORM models for the AI Stock Researcher.
Designed for SQLite initially; easily migrated to PostgreSQL.
"""

from __future__ import annotations
from datetime import datetime
from typing import Optional

from sqlalchemy import (
    Column, Integer, String, Float, Text, DateTime,
    ForeignKey, Boolean, JSON
)
from sqlalchemy.orm import relationship, DeclarativeBase
import pytz

IST = pytz.timezone("Asia/Kolkata")


def _now() -> datetime:
    return datetime.now(IST).replace(tzinfo=None)   # Store as naive UTC-aware IST


class Base(DeclarativeBase):
    pass


class Company(Base):
    """Stores identified company information."""
    __tablename__ = "companies"

    id = Column(Integer, primary_key=True, autoincrement=True)
    nse_ticker = Column(String(20), unique=True, nullable=False, index=True)
    bse_code = Column(String(20), nullable=True)
    company_name = Column(String(255), nullable=False)
    sector = Column(String(100), nullable=True)
    industry = Column(String(100), nullable=True)
    description = Column(Text, nullable=True)
    created_at = Column(DateTime, default=_now)
    updated_at = Column(DateTime, default=_now, onupdate=_now)

    research_runs = relationship("ResearchRun", back_populates="company")

    def __repr__(self):
        return f"<Company(nse_ticker={self.nse_ticker}, name={self.company_name})>"


class ResearchRun(Base):
    """Each time a company is researched, a ResearchRun record is created."""
    __tablename__ = "research_runs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    company_id = Column(Integer, ForeignKey("companies.id"), nullable=False)
    started_at = Column(DateTime, default=_now)
    completed_at = Column(DateTime, nullable=True)
    status = Column(String(20), default="running")  # running | completed | failed
    final_score = Column(Float, nullable=True)
    score_label = Column(String(50), nullable=True)
    research_confidence = Column(Float, nullable=True)

    # Serialized full result as JSON
    full_result_json = Column(Text, nullable=True)

    company = relationship("Company", back_populates="research_runs")
    agent_results = relationship("AgentResult", back_populates="research_run")
    news_items = relationship("NewsItem", back_populates="research_run")
    flags = relationship("ResearchFlag", back_populates="research_run")

    def __repr__(self):
        return f"<ResearchRun(id={self.id}, company_id={self.company_id}, score={self.final_score})>"


class AgentResult(Base):
    """Stores individual agent outputs for a research run."""
    __tablename__ = "agent_results"

    id = Column(Integer, primary_key=True, autoincrement=True)
    research_run_id = Column(Integer, ForeignKey("research_runs.id"), nullable=False)
    agent_name = Column(String(50), nullable=False)
    score = Column(Float, nullable=True)
    status = Column(String(20), default="completed")  # completed | failed | skipped
    result_json = Column(Text, nullable=True)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime, default=_now)

    research_run = relationship("ResearchRun", back_populates="agent_results")

    def __repr__(self):
        return f"<AgentResult(agent={self.agent_name}, score={self.score})>"


class FinancialMetric(Base):
    """Stores individual financial metrics for a company."""
    __tablename__ = "financial_metrics"

    id = Column(Integer, primary_key=True, autoincrement=True)
    company_id = Column(Integer, ForeignKey("companies.id"), nullable=False)
    metric_name = Column(String(100), nullable=False)
    value = Column(Float, nullable=True)
    value_str = Column(String(100), nullable=True)
    period = Column(String(20), nullable=True)    # e.g. "FY2025", "Q2FY25"
    period_type = Column(String(10), nullable=True)  # "annual" | "quarterly"
    source = Column(String(100), nullable=True)
    created_at = Column(DateTime, default=_now)

    def __repr__(self):
        return f"<FinancialMetric({self.metric_name}={self.value}, period={self.period})>"


class NewsItem(Base):
    """Stores news articles retrieved during a research run."""
    __tablename__ = "news_items"

    id = Column(Integer, primary_key=True, autoincrement=True)
    research_run_id = Column(Integer, ForeignKey("research_runs.id"), nullable=False)
    headline = Column(Text, nullable=False)
    summary = Column(Text, nullable=True)
    sentiment = Column(String(20), nullable=True)   # Positive | Neutral | Negative
    importance = Column(String(30), nullable=True)  # Material | Moderately Relevant | Low Relevance
    published_date = Column(String(20), nullable=True)
    source = Column(String(100), nullable=True)
    url = Column(Text, nullable=True)
    created_at = Column(DateTime, default=_now)

    research_run = relationship("ResearchRun", back_populates="news_items")


class ResearchFlag(Base):
    """Stores green/red flags detected during a research run."""
    __tablename__ = "research_flags"

    id = Column(Integer, primary_key=True, autoincrement=True)
    research_run_id = Column(Integer, ForeignKey("research_runs.id"), nullable=False)
    flag_type = Column(String(10), nullable=False)  # "green" | "red"
    title = Column(String(200), nullable=False)
    reason = Column(Text, nullable=True)
    evidence = Column(Text, nullable=True)
    source = Column(String(200), nullable=True)
    source_url = Column(Text, nullable=True)
    confidence = Column(Float, nullable=True)
    agent_name = Column(String(50), nullable=True)
    importance = Column(String(20), nullable=True)
    created_at = Column(DateTime, default=_now)

    research_run = relationship("ResearchRun", back_populates="flags")
