"""
Main Streamlit dashboard — wires together all UI components.
"""
from __future__ import annotations
import streamlit as st
from datetime import datetime
import pytz

import config
from ui.score_cards import render_overall_score, render_agent_score_grid, render_ml_panel
from ui.flags import render_flags, render_news_section
from ui.charts import render_price_chart, render_revenue_profit_chart, render_margin_chart, render_radar_chart


IST = pytz.timezone("Asia/Kolkata")


def render_header() -> None:
    """Top navigation / branding header."""
    st.markdown("""
    <div style="
        display: flex;
        align-items: center;
        gap: 16px;
        padding: 8px 0 24px 0;
        border-bottom: 1px solid rgba(255,255,255,0.06);
        margin-bottom: 28px;
    ">
        <div style="
            background: linear-gradient(135deg, #7C4DFF 0%, #2979FF 100%);
            border-radius: 12px;
            width: 44px;
            height: 44px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 22px;
            flex-shrink: 0;
        ">📊</div>
        <div>
            <div style="font-size: 22px; font-weight: 800; color: #fff; line-height: 1.2;">
                AI Multi-Agent Stock Researcher
            </div>
            <div style="font-size: 13px; color: #888; margin-top: 2px;">
                Indian NSE/BSE Research & Decision-Support System
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_search_box() -> str:
    """Render the main search input."""
    st.markdown("""
    <div style="
        text-align: center;
        padding: 24px 0 8px 0;
    ">
        <div style="font-size: 32px; font-weight: 800; color: #fff; margin-bottom: 8px;">
            Research an Indian Stock
        </div>
        <div style="font-size: 15px; color: #888; margin-bottom: 24px;">
            Enter a company name or NSE ticker — e.g. <code>Reliance Industries</code> or <code>RELIANCE</code>
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([4, 1])
    with col1:
        user_input = st.text_input(
            label="Company name or ticker",
            placeholder="e.g. TCS, INFY, Reliance, HDFCBANK...",
            label_visibility="collapsed",
            key="company_search_input",
        )
    with col2:
        analyze_clicked = st.button(
            "🔍 Analyze",
            use_container_width=True,
            type="primary",
            key="analyze_btn",
        )

    return user_input, analyze_clicked


def render_company_banner(result: dict) -> None:
    """Render the company identification banner."""
    name = result.get("company_name", "Unknown")
    ticker = result.get("nse_ticker", "")
    bse = result.get("bse_code", "")
    sector = result.get("sector", "")
    description = result.get("company_description", "")

    bse_str = f"&nbsp;&nbsp;|&nbsp;&nbsp;BSE: {bse}" if bse else ""
    sector_str = f"&nbsp;&nbsp;|&nbsp;&nbsp;{sector}" if sector else ""

    st.markdown(f"""
    <div style="
        background: linear-gradient(135deg, rgba(124,77,255,0.12) 0%, rgba(41,121,255,0.08) 100%);
        border: 1px solid rgba(124,77,255,0.3);
        border-radius: 16px;
        padding: 20px 24px;
        margin-bottom: 24px;
    ">
        <div style="font-size: 24px; font-weight: 800; color: #fff; margin-bottom: 6px;">
            {name}
        </div>
        <div style="font-size: 14px; color: #aaa;">
            NSE: <span style="color:#7C4DFF; font-weight:600;">{ticker}</span>
            {bse_str}{sector_str}
        </div>
        {f'<div style="font-size:13px;color:#888;margin-top:8px;">{description}</div>' if description else ''}
    </div>
    """, unsafe_allow_html=True)


def render_research_timestamp(result: dict) -> None:
    """Render the research timestamp / data freshness info."""
    completed_at = result.get("research_completed_at", "")
    latest_news = result.get("latest_news_date", "N/A")

    try:
        dt = datetime.fromisoformat(completed_at)
        completed_str = dt.strftime("%d %b %Y, %I:%M %p")
    except Exception:
        completed_str = completed_at[:19] if completed_at else "Unknown"

    st.markdown(f"""
    <div style="
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 10px;
        padding: 12px 18px;
        margin: 16px 0;
        display: flex;
        gap: 24px;
        flex-wrap: wrap;
    ">
        <span style="font-size:12px; color:#888;">
            🕐 Research completed: <strong style="color:#ccc;">{completed_str} IST</strong>
        </span>
        <span style="font-size:12px; color:#888;">
            📰 Latest news checked: <strong style="color:#ccc;">{latest_news}</strong>
        </span>
        <span style="font-size:12px; color:#888;">
            📊 Financial data: <strong style="color:#ccc;">Latest available from yfinance / Screener.in</strong>
        </span>
    </div>
    """, unsafe_allow_html=True)


def render_investment_narrative(result: dict) -> None:
    """Render the Lead Agent's investment narrative."""
    summary = result.get("investment_summary", "")
    strengths = result.get("key_strengths", [])
    concerns = result.get("key_concerns", [])
    adjustment_reasoning = result.get("adjustment_reasoning", "")

    if not summary and not strengths:
        return

    st.subheader("🔬 Research Summary")

    if summary:
        st.markdown(f"""
        <div style="
            background: rgba(124,77,255,0.06);
            border-left: 3px solid #7C4DFF;
            border-radius: 8px;
            padding: 16px 18px;
            margin: 12px 0;
            font-size: 15px;
            line-height: 1.7;
            color: #ddd;
        ">
            {summary}
        </div>
        """, unsafe_allow_html=True)

    col_s, col_c = st.columns(2)

    with col_s:
        if strengths:
            st.markdown("**✅ Key Strengths**")
            for s in strengths:
                st.markdown(f"- {s}")

    with col_c:
        if concerns:
            st.markdown("**⚠️ Key Concerns**")
            for c in concerns:
                st.markdown(f"- {c}")

    if adjustment_reasoning:
        with st.expander("ℹ️ Score adjustment note", expanded=False):
            adj = result.get("lead_adjustment", 0)
            st.caption(f"Lead Agent applied a {adj:+.1f} adjustment: {adjustment_reasoning}")


def render_evidence_section(result: dict) -> None:
    """Render the evidence / source traceability section."""
    evidence = result.get("evidence", [])
    if not evidence:
        return

    with st.expander(f"🔗 Source Evidence ({len(evidence)} items)", expanded=False):
        for ev in evidence[:15]:
            claim = ev.get("claim", "")
            source = ev.get("source_name", "")
            url = ev.get("source_url", "")
            pub_date = ev.get("publication_date", "")
            agent = ev.get("agent_name", "")
            confidence = ev.get("confidence", 0)

            source_link = f"[{source}]({url})" if url else source
            st.markdown(
                f"**{claim}** — Source: {source_link} | Date: {pub_date} | "
                f"Agent: `{agent}` | Confidence: {confidence:.0%}",
                unsafe_allow_html=False,
            )
            st.divider()


def render_metric_glossary() -> None:
    """Expandable glossary of financial metrics for beginners."""
    with st.expander("📚 Financial Terms Glossary (Beginner Guide)", expanded=False):
        terms = {
            "P/E Ratio (Price-to-Earnings)": (
                "How much investors pay for every ₹1 of the company's profit. "
                "Higher P/E = market expects strong growth, but may be expensive."
            ),
            "P/B Ratio (Price-to-Book)": (
                "Share price divided by book value per share. Compares market price to actual asset value."
            ),
            "ROE (Return on Equity)": (
                "Profit generated per ₹100 of shareholders' money. Higher ROE = more efficient use of capital."
            ),
            "ROCE (Return on Capital Employed)": (
                "Return generated on all capital (equity + debt). A good overall efficiency measure."
            ),
            "EBITDA": (
                "Earnings Before Interest, Tax, Depreciation & Amortisation. "
                "A measure of core operating profitability."
            ),
            "EPS (Earnings Per Share)": (
                "Net profit divided by total shares. Higher and growing EPS is generally positive."
            ),
            "Debt-to-Equity Ratio": (
                "Total debt divided by total equity. Lower = more financially stable. "
                "Above 2x may indicate high leverage."
            ),
            "Free Cash Flow (FCF)": (
                "Cash left after paying for operations and investments. "
                "Positive FCF means the company generates real cash."
            ),
            "RSI (Relative Strength Index)": (
                "Technical indicator from 0–100. Above 70 = possibly overbought. "
                "Below 30 = possibly oversold. Between = neutral."
            ),
            "Moving Average (MA 50 / MA 200)": (
                "Average stock price over 50 or 200 days. "
                "Price above MA = positive momentum. Price below = weak momentum."
            ),
        }
        for term, explanation in terms.items():
            st.markdown(f"**{term}**")
            st.caption(explanation)
            st.markdown("")


def render_missing_data_notice(result: dict) -> None:
    """Show a notice if some agents failed or data was unavailable."""
    missing = result.get("missing_agents", [])
    notes = result.get("scoring_notes", "")

    if missing:
        st.warning(
            f"⚠️ **Incomplete analysis:** Data was unavailable for: "
            f"{', '.join(missing)}. "
            f"The score has been recalculated using only available data. "
            f"Please treat results with caution."
        )
    if notes:
        st.caption(f"ℹ️ {notes}")


def render_disclaimer() -> None:
    """Render the safety disclaimer."""
    st.markdown("---")
    st.caption(config.DISCLAIMER)


def render_full_result(result: dict) -> None:
    """Render the complete analysis result dashboard."""

    # Error state
    if result.get("status") == "failed":
        st.error(f"❌ Analysis failed: {result.get('error', 'Unknown error')}")
        st.caption("Please check the company name or NSE ticker and try again.")
        return

    render_company_banner(result)
    render_research_timestamp(result)
    render_missing_data_notice(result)

    # ── Score section ──────────────────────────────────────────────
    render_overall_score(result)

    col_radar, col_bar = st.columns([1, 1])
    with col_radar:
        render_radar_chart(result)
    with col_bar:
        render_agent_score_grid(result)

    st.markdown("---")

    # ── Investment narrative ───────────────────────────────────────
    render_investment_narrative(result)
    quant = result.get("quantitative")
    if quant:
        with st.expander("Quantitative forecast", expanded=True):
            if quant["status"] == "completed":
                forecast = quant["forecast"]
                st.write(f"{forecast['model']} · {forecast['horizon']} sessions · "
                         f"{forecast['direction']} · estimated P(up) {forecast['up_probability']:.1%}")
                st.caption(f"Forecast as of {forecast['as_of']}")
                st.write(quant["models"][forecast["model"]])
                for warning in quant["verification"]["warnings"]:
                    st.warning(warning)
                st.link_button("Historical price source", quant["source"]["url"])
            else:
                st.warning(quant["error"])
    with st.expander("Specialist execution"):
        st.write(result.get("agent_execution", {}))

    st.markdown("---")

    # ── Flags ─────────────────────────────────────────────────────
    st.subheader("🚦 Green & Red Flags")
    render_flags(result)

    st.markdown("---")

    # ── Charts ────────────────────────────────────────────────────
    st.subheader("📈 Financial Charts")
    tab_price, tab_financials, tab_margins = st.tabs(["Price Chart", "Revenue & Profit", "Margins"])

    with tab_price:
        render_price_chart(result)

    with tab_financials:
        render_revenue_profit_chart(result)

    with tab_margins:
        render_margin_chart(result)

    st.markdown("---")

    # ── News ──────────────────────────────────────────────────────
    render_news_section(result)

    st.markdown("---")

    # ── ML Panel ──────────────────────────────────────────────────
    render_ml_panel(result.get("ml_result"))

    # ── Evidence & Sources ────────────────────────────────────────
    render_evidence_section(result)

    # ── Glossary ──────────────────────────────────────────────────
    render_metric_glossary()

    # ── Validation debug ──────────────────────────────────────────
    validation = result.get("validation", {})
    for issue in validation.get("issues", []):
        st.warning(issue)
    if validation.get("corrections"):
        with st.expander("🔧 Validation corrections applied", expanded=False):
            for c in validation.get("corrections", []):
                st.caption(f"• {c}")

    render_disclaimer()
