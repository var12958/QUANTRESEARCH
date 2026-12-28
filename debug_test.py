"""
Debug script: trace the complete pipeline for a stock.
Run with: python debug_test.py
"""
import sys
from loguru import logger

# Reconfigure loguru for console output
logger.remove()
logger.add(sys.stdout, level="DEBUG", format="<green>{time:HH:mm:ss}</green> | <level>{level}</level> | {message}")

print("\n" + "="*70)
print("STOCK RESEARCH PIPELINE DEBUG TRACE")
print("="*70 + "\n")

TICKER = "TCS"

# ── 1. Check JSON extraction ─────────────────────────────────────────────────
from agents.base_agent import _extract_json

print("[JSON] Testing _extract_json...")
r1 = _extract_json('{"score": 7.5, "score_reasoning": "test"}')
r2 = _extract_json('```json\n{"score": 7.5, "score_reasoning": "test"}\n```')
r3 = _extract_json('Some text {"score": 7.5, "score_reasoning": "test"} after')
r4 = _extract_json('No JSON here at all')
print(f"  raw json:      {r1}")
print(f"  code block:    {r2}")
print(f"  embedded:      {r3}")
print(f"  no json:       {r4}")

# ── 2. LLM availability ──────────────────────────────────────────────────────
print("\n[LLM] Checking availability...")
from agents.base_agent import BaseAgent, _GEMINI_AVAILABLE
import config
print(f"  _GEMINI_AVAILABLE: {_GEMINI_AVAILABLE}")
print(f"  GOOGLE_API_KEY set: {bool(config.GOOGLE_API_KEY)}")
agent = BaseAgent()
print(f"  agent._llm is not None: {agent._llm is not None}")

# ── 3. Company identification ────────────────────────────────────────────────
print(f"\n[COMPANY] Identifying: {TICKER}")
from agents.company_agent import CompanyAgent
company_agent = CompanyAgent()
try:
    company = company_agent.run(TICKER, validate_market=True)
    print(f"  company_name: {company.company_name}")
    print(f"  nse_ticker:   {company.nse_ticker}")
    print(f"  sector:       {company.sector}")
    print(f"  confidence:   {company.confidence}")
except Exception as e:
    print(f"  ERROR: {e}")
    import traceback; traceback.print_exc()
    sys.exit(1)

# ── 4. Financial data ────────────────────────────────────────────────────────
print(f"\n[DATA] Fetching financial data for {company.nse_ticker}...")
from services.financial_service import FinancialService
from services.market_service import MarketService
fin_svc = FinancialService()
mkt_svc = MarketService()
financial_data = fin_svc.get_annual_financials(company.nse_ticker)
price_data = mkt_svc.get_price_data(company.nse_ticker)
print(f"  Revenue (latest): {financial_data.revenue[-1] if financial_data.revenue else 'None'}")
print(f"  Net Profit (latest): {financial_data.net_profit[-1] if financial_data.net_profit else 'None'}")
print(f"  ROE: {financial_data.roe}")
print(f"  D/E: {financial_data.debt_to_equity}")
print(f"  Current Price: {price_data.current_price}")
print(f"  P/E: {price_data.pe_ratio}")
print(f"  Financial data error: {financial_data.error}")
print(f"  Price data error: {price_data.error}")

# ── 5. Run each agent ────────────────────────────────────────────────────────
from utils.source_tracker import SourceTracker
tracker = SourceTracker()

print(f"\n[AGENT] Running Fundamental Agent...")
from agents.fundamental_agent import FundamentalAgent
fa = FundamentalAgent()
fund_result = fa.run(company, tracker)
print(f"  score:  {fund_result.get('score', 'MISSING')}")
print(f"  status: {fund_result.get('status', 'MISSING')}")
print(f"  score_reasoning: {str(fund_result.get('score_reasoning', ''))[:100]}")

print(f"\n[AGENT] Running Financial Agent...")
from agents.financial_agent import FinancialAgent
fia = FinancialAgent()
fin_result = fia.run(company, tracker)
print(f"  score:  {fin_result.get('score', 'MISSING')}")
print(f"  status: {fin_result.get('status', 'MISSING')}")
print(f"  score_reasoning: {str(fin_result.get('score_reasoning', ''))[:100]}")

print(f"\n[AGENT] Running News Agent...")
from agents.news_agent import NewsAgent
na = NewsAgent()
news_result = na.run(company, tracker)
print(f"  score:  {news_result.get('score', 'MISSING')}")
print(f"  status: {news_result.get('status', 'MISSING')}")
print(f"  overall_sentiment: {news_result.get('overall_sentiment', 'MISSING')}")

print(f"\n[AGENT] Running Management Agent...")
from agents.management_agent import ManagementAgent
ma = ManagementAgent()
mgmt_result = ma.run(company, tracker)
print(f"  score:  {mgmt_result.get('score', 'MISSING')}")
print(f"  status: {mgmt_result.get('status', 'MISSING')}")

print(f"\n[AGENT] Running Risk Agent...")
from agents.risk_agent import RiskAgent
ra = RiskAgent()
risk_result = ra.run(company, tracker)
print(f"  score:  {risk_result.get('score', 'MISSING')}")
print(f"  status: {risk_result.get('status', 'MISSING')}")

print(f"\n[AGENT] Running Valuation Agent...")
from agents.valuation_agent import ValuationAgent
va = ValuationAgent()
val_result = va.run(company, tracker)
print(f"  score:  {val_result.get('score', 'MISSING')}")
print(f"  status: {val_result.get('status', 'MISSING')}")

print(f"\n[AGENT] Running Technical Agent...")
from agents.technical_agent import TechnicalAgent
ta = TechnicalAgent()
tech_result = ta.run(company, tracker)
print(f"  score:  {tech_result.get('score', 'MISSING')}")
print(f"  status: {tech_result.get('status', 'MISSING')}")

# ── 6. Scoring ───────────────────────────────────────────────────────────────
agent_results = {
    "fundamental": fund_result,
    "financial": fin_result,
    "news": news_result,
    "management": mgmt_result,
    "risk": risk_result,
    "valuation": val_result,
    "technical": tech_result,
}

print(f"\n[SCORING] Building agent scores...")
from scoring.scoring_engine import ScoringEngine
engine = ScoringEngine()
agent_scores = engine.build_agent_scores(agent_results)

print(f"\n[SCORING] Per-agent scores going into the engine:")
for s in agent_scores:
    print(f"  {s.agent_name:15s} score={s.score}  weight={s.weight}  status={s.status}  is_available={s.is_available}")

scoring_result = engine.compute_base_score(agent_scores)
print(f"\n[SCORING] Base score:  {scoring_result.base_score}")
print(f"[SCORING] Missing agents: {scoring_result.missing_agents}")
print(f"[SCORING] Available weight: {scoring_result.available_weight}")
print(f"[SCORING] Score label: {scoring_result.score_label}")

# ── 7. Score band check ───────────────────────────────────────────────────────
print(f"\n[BAND] Testing get_score_band for various scores...")
from config import get_score_band
for score in [3.0, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 8.0, 9.0, 10.0]:
    band = get_score_band(score)
    print(f"  score={score} -> label='{band['label']}'")

print("\n" + "="*70)
print("DEBUG TRACE COMPLETE")
print("="*70)
