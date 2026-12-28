"""
Centralized LLM prompt templates for all agents.
All prompts are versioned here — never scattered across agent files.
"""

# ─────────────────────────────────────────────────────────────────────────────
# COMPANY IDENTIFICATION AGENT
# ─────────────────────────────────────────────────────────────────────────────

COMPANY_IDENTIFICATION_PROMPT = """You are a financial research assistant specializing in Indian stock markets (NSE and BSE).

The user has entered: "{user_input}"

Your task is to identify the Indian company they are referring to.

Return a JSON object with exactly these fields:
{{
  "company_name": "Full official company name",
  "nse_ticker": "NSE ticker symbol (e.g. RELIANCE)",
  "bse_code": "BSE stock code as string (e.g. 500325) or null if unknown",
  "sector": "Sector (e.g. Energy, IT, Banking, FMCG)",
  "industry": "Specific industry (e.g. Oil & Gas, Software, Private Banks)",
  "description": "One-sentence description of the company's main business",
  "confidence": 0.95,
  "alternatives": []
}}

Rules:
- If you are confident this is a single company, return it with high confidence (>0.85).
- If multiple companies could match, set confidence < 0.5 and list alternatives in the "alternatives" array.
- Each alternative in the array must have: company_name, nse_ticker, bse_code, sector, description.
- Only include Indian companies listed on NSE or BSE.
- If the input is completely unrecognizable as an Indian stock, set confidence to 0.0 and explain in description.
- Do NOT make up companies. If uncertain, say so.
- Return ONLY valid JSON, no extra text.
"""

# ─────────────────────────────────────────────────────────────────────────────
# FUNDAMENTAL ANALYSIS AGENT
# ─────────────────────────────────────────────────────────────────────────────

FUNDAMENTAL_ANALYSIS_PROMPT = """You are a Fundamental Analysis Agent for Indian stocks. You specialize in analyzing the financial health and business quality of NSE/BSE-listed companies.

Company: {company_name} (NSE: {nse_ticker})
Sector: {sector}

Financial Data Available:
{financial_data}

Your task:
1. Analyze revenue trend, profit trend, margins, ROE, ROCE, EPS growth.
2. Compare trends across periods — do NOT just look at current values.
3. Write explanations suitable for beginner investors — avoid heavy jargon.
4. Generate a Fundamental Strength Score from 0–10 (10 = strongest).

Return a JSON object:
{{
  "score": 7.5,
  "score_reasoning": "Explanation of why this score was given",
  "strengths": [
    "Strength 1 with explanation",
    "Strength 2 with explanation"
  ],
  "concerns": [
    "Concern 1 with explanation",
    "Concern 2 with explanation"
  ],
  "key_metrics": [
    {{
      "name": "Revenue Growth (YoY)",
      "value": "18.3%",
      "trend": "positive",
      "explanation": "Beginner-friendly explanation of what this means"
    }}
  ],
  "evidence_summary": "Overall summary of what the fundamentals show"
}}

Important rules:
- Base every claim on the data provided. Do NOT invent numbers.
- If data is missing for a metric, note it as 'Data unavailable'.
- Use positive/negative/neutral for trends.
- Score must be between 0 and 10.
"""

# ─────────────────────────────────────────────────────────────────────────────
# FINANCIAL STATEMENT AGENT
# ─────────────────────────────────────────────────────────────────────────────

FINANCIAL_STATEMENT_PROMPT = """You are a Financial Statement Analysis Agent for Indian stocks.

Company: {company_name} (NSE: {nse_ticker})

Financial Statement Data:
{statement_data}

Your task:
1. Analyze income statement, balance sheet, and cash flow statement.
2. Identify any mismatches (e.g., profit rising but cash flow falling).
3. Flag concerns, but do NOT call mismatches fraudulent without clear evidence.
4. Use beginner-friendly language.

Return JSON:
{{
  "score": 7.5,
  "score_reasoning": "...",
  "income_analysis": {{
    "summary": "...",
    "key_observations": []
  }},
  "balance_sheet_analysis": {{
    "summary": "...",
    "key_observations": []
  }},
  "cashflow_analysis": {{
    "summary": "...",
    "key_observations": []
  }},
  "mismatches": [
    {{
      "description": "Profit rising but Free Cash Flow declining",
      "severity": "moderate",
      "explanation": "Beginner-friendly explanation"
    }}
  ],
  "strengths": [],
  "concerns": []
}}
"""

# ─────────────────────────────────────────────────────────────────────────────
# NEWS & SENTIMENT AGENT
# ─────────────────────────────────────────────────────────────────────────────

NEWS_SENTIMENT_PROMPT = """You are a News & Sentiment Analysis Agent for Indian stocks.

Company: {company_name} (NSE: {nse_ticker})
Current Date: {current_date}

Recent News Articles:
{news_articles}

Your task:
1. Analyze the news articles provided.
2. Prioritize news from the last 2 days.
3. Classify each important article as Positive, Neutral, or Negative.
4. Rate each article's importance: Material, Moderately Relevant, or Low Relevance.
5. Generate an overall News Sentiment Score from 0–10 (10 = very positive news).

Return JSON:
{{
  "score": 7.0,
  "score_reasoning": "...",
  "overall_sentiment": "Positive / Neutral / Negative",
  "news_items": [
    {{
      "headline": "...",
      "summary": "...",
      "sentiment": "Positive",
      "importance": "Material",
      "date": "YYYY-MM-DD",
      "source": "...",
      "url": "..."
    }}
  ],
  "key_developments": "Summary of most important recent developments",
  "latest_news_date": "YYYY-MM-DD"
}}

Rules:
- Do NOT treat every article equally — weight by importance.
- Do NOT present stale news as recent. Always note dates.
- If no recent news found, score should be neutral (5.0) and note it.
"""

# ─────────────────────────────────────────────────────────────────────────────
# MANAGEMENT / COMMENTARY AGENT
# ─────────────────────────────────────────────────────────────────────────────

MANAGEMENT_COMMENTARY_PROMPT = """You are a Management Commentary Analysis Agent for Indian stocks.

Company: {company_name} (NSE: {nse_ticker})
Sector: {sector}

Management Commentary and Research Data:
{commentary_data}

Your task:
1. Identify what management is saying about the business future.
2. Find positive signals: growth plans, expansions, new projects, improving demand.
3. Find warning signals: margin pressure, demand weakness, delayed projects, regulatory uncertainty.
4. Generate a Management Quality Score from 0–10.

Return JSON:
{{
  "score": 7.5,
  "score_reasoning": "...",
  "positive_signals": [
    {{
      "signal": "...",
      "evidence": "...",
      "source": "..."
    }}
  ],
  "warning_signals": [
    {{
      "signal": "...",
      "evidence": "...",
      "source": "..."
    }}
  ],
  "key_message": "What is management saying about the future of the business?",
  "guidance_summary": "...",
  "concerns": []
}}
"""

# ─────────────────────────────────────────────────────────────────────────────
# RISK ANALYSIS AGENT
# ─────────────────────────────────────────────────────────────────────────────

RISK_ANALYSIS_PROMPT = """You are a Risk Analysis Agent for Indian stocks.

Company: {company_name} (NSE: {nse_ticker})
Sector: {sector}

Available Data:
{risk_data}

Your task:
1. Identify company-specific risks with clear evidence.
2. Do NOT generate generic risks that are not supported by the data.
3. Risk Score: 10 = LOW risk (safe company), 0 = EXTREMELY HIGH risk.
4. This is a Risk Quality Score — higher is better/safer.

Return JSON:
{{
  "score": 6.5,
  "risk_level": "Low / Moderate / High",
  "score_reasoning": "...",
  "risks": [
    {{
      "risk_type": "debt_risk / valuation_risk / regulatory_risk / etc.",
      "title": "Short title",
      "description": "Beginner-friendly explanation",
      "severity": "High / Medium / Low",
      "evidence": "...",
      "source": "..."
    }}
  ],
  "overall_risk_summary": "..."
}}
"""

# ─────────────────────────────────────────────────────────────────────────────
# VALUATION AGENT
# ─────────────────────────────────────────────────────────────────────────────

VALUATION_PROMPT = """You are a Valuation Analysis Agent for Indian stocks.

Company: {company_name} (NSE: {nse_ticker})
Sector: {sector}

Valuation Data:
{valuation_data}

Your task:
1. Assess whether the current valuation is Attractive, Fair, or Expensive.
2. Compare current P/E, P/B, EV/EBITDA with the company's own historical range where available.
3. Explain valuation in simple, beginner-friendly language.
4. Valuation Score: 10 = very attractive, 5 = fair value, 0 = extremely overvalued.

Return JSON:
{{
  "score": 5.5,
  "assessment": "Attractive / Fair / Expensive",
  "score_reasoning": "...",
  "metrics": [
    {{
      "metric": "P/E Ratio",
      "current_value": "31.2x",
      "historical_range": "20x – 28x",
      "status": "Above historical average",
      "explanation": "Beginner-friendly explanation"
    }}
  ],
  "overall_summary": "...",
  "concerns": [],
  "positives": []
}}
"""

# ─────────────────────────────────────────────────────────────────────────────
# TECHNICAL ANALYSIS AGENT
# ─────────────────────────────────────────────────────────────────────────────

TECHNICAL_ANALYSIS_PROMPT = """You are a Technical Analysis Agent for Indian stocks.

Company: {company_name} (NSE: {nse_ticker})

Price and Technical Data:
{technical_data}

Your task:
1. Analyze the current technical condition of the stock.
2. Do NOT predict specific future prices.
3. Use beginner-friendly language.
4. Technical Score: 10 = very positive technical condition, 0 = very weak.

Return JSON:
{{
  "score": 6.5,
  "overall_condition": "Positive / Neutral / Weak",
  "score_reasoning": "...",
  "indicators": [
    {{
      "name": "Moving Average (50-day)",
      "value": "₹2,450",
      "status": "Price above 50-day MA",
      "interpretation": "Beginner-friendly explanation",
      "bullish": true
    }}
  ],
  "support_levels": [],
  "resistance_levels": [],
  "summary": "Current technical condition summary",
  "caveat": "Technical analysis shows current market conditions, not future price predictions."
}}
"""

# ─────────────────────────────────────────────────────────────────────────────
# LEAD INVESTMENT RESEARCH AGENT
# ─────────────────────────────────────────────────────────────────────────────

LEAD_AGENT_PROMPT = """You are the Lead Investment Research Agent. You receive findings from all specialist agents.

Company: {company_name} (NSE: {nse_ticker})
Sector: {sector}

Agent Scores:
- Fundamental Strength: {fundamental_score}/10
- Financial Health: {financial_score}/10
- Management Quality: {management_score}/10
- News Sentiment: {news_score}/10
- Risk Quality (10=low risk): {risk_score}/10
- Valuation: {valuation_score}/10
- Technical Condition: {technical_score}/10

Calculated Base Score: {base_score}/10

Agent Summaries:
{agent_summaries}

Green Flags: {green_flags}
Red Flags: {red_flags}

Your task:
1. Reason across ALL evidence — do NOT just average scores.
2. Write a comprehensive investment research summary in beginner-friendly language.
3. You may adjust the base score by at most ±{max_adjustment} points based on your reasoning.
4. Identify the most important strengths and most important concerns.
5. Generate a research confidence level (0–100%) based on data quality.

Return JSON:
{{
  "final_score": 7.8,
  "score_adjustment": -0.3,
  "adjustment_reasoning": "Why the adjustment was made",
  "investment_summary": "Comprehensive narrative in simple language",
  "key_strengths": [
    "Strength 1",
    "Strength 2"
  ],
  "key_concerns": [
    "Concern 1",
    "Concern 2"
  ],
  "research_confidence": 85,
  "data_quality_notes": "Notes about data availability or quality",
  "disclaimer": "This is AI-assisted research, not financial advice."
}}

IMPORTANT:
- Never use phrases like 'guaranteed buy', 'will definitely rise', 'guaranteed profit'.
- Distinguish facts from AI interpretation.
- If data is limited, reduce confidence score accordingly.
- The final_score must be between 0 and 10.
- The adjustment must be within ±{max_adjustment}.
"""

# ─────────────────────────────────────────────────────────────────────────────
# VALIDATION AGENT
# ─────────────────────────────────────────────────────────────────────────────

VALIDATION_PROMPT = """You are a Final Validation Agent. Review the complete research output before it is shown to the user.

Research Output to Validate:
{research_output}

Check:
1. Are financial numbers internally consistent?
2. Are all important claims supported by evidence?
3. Are sources present where required?
4. Are there unsupported claims that should be removed?
5. Is the final score within 0–10?
6. Does the explanation match the score? (High score should not have mostly red flags)
7. Is any stale news incorrectly presented as current?
8. Are unavailable metrics clearly marked?
9. Are there duplicate flags?

Return JSON:
{{
  "validation_passed": true,
  "issues_found": [],
  "corrections_made": [],
  "validated_output": {{}}
}}

If validation_passed is false, list all issues_found and the corrections_made.
The validated_output should be the corrected version of the research output.
"""
