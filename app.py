"""
AI Multi-Agent Stock Researcher — Main Streamlit App
=====================================================
Entry point: streamlit run app.py

This file ONLY handles:
1. Streamlit page config and global CSS
2. Session state management
3. Routing between search and result views
4. Calling the research pipeline

All business logic is in agents/, services/, scoring/, workflow/.
All UI components are in ui/.
"""

import streamlit as st
import json
from datetime import datetime

# ── Page config (must be first Streamlit call) ─────────────────────────────
st.set_page_config(
    page_title="AI Stock Researcher",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Import Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    /* Global resets */
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, sans-serif !important;
    }

    /* Dark background */
    .stApp {
        background: #0d0d12 !important;
    }

    /* Main content area */
    .main .block-container {
        padding: 24px 32px !important;
        max-width: 1200px;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: #121218 !important;
        border-right: 1px solid rgba(255,255,255,0.06) !important;
    }
    [data-testid="stSidebar"] .block-container {
        padding: 20px 16px !important;
    }

    /* Inputs */
    .stTextInput > div > div > input {
        background: rgba(255,255,255,0.05) !important;
        border: 1.5px solid rgba(255,255,255,0.12) !important;
        border-radius: 10px !important;
        color: #fff !important;
        font-size: 15px !important;
        padding: 10px 14px !important;
        transition: border-color 0.2s ease !important;
    }
    .stTextInput > div > div > input:focus {
        border-color: #7C4DFF !important;
        box-shadow: 0 0 0 2px rgba(124,77,255,0.2) !important;
    }

    /* Primary button */
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #7C4DFF 0%, #2979FF 100%) !important;
        border: none !important;
        border-radius: 10px !important;
        color: #fff !important;
        font-weight: 700 !important;
        font-size: 14px !important;
        padding: 10px 20px !important;
        transition: opacity 0.2s, transform 0.1s !important;
        box-shadow: 0 4px 20px rgba(124,77,255,0.3) !important;
    }
    .stButton > button[kind="primary"]:hover {
        opacity: 0.92 !important;
        transform: translateY(-1px) !important;
    }

    /* Secondary button */
    .stButton > button:not([kind="primary"]) {
        background: rgba(255,255,255,0.05) !important;
        border: 1px solid rgba(255,255,255,0.1) !important;
        border-radius: 10px !important;
        color: #ccc !important;
    }

    /* Expanders */
    .streamlit-expanderHeader {
        background: rgba(255,255,255,0.03) !important;
        border-radius: 8px !important;
        color: #ccc !important;
        font-size: 13px !important;
    }
    .streamlit-expanderContent {
        border: 1px solid rgba(255,255,255,0.06) !important;
        border-radius: 0 0 8px 8px !important;
        background: rgba(0,0,0,0.2) !important;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background: rgba(255,255,255,0.03) !important;
        border-radius: 10px !important;
        gap: 4px !important;
        padding: 4px !important;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px !important;
        color: #888 !important;
        font-size: 13px !important;
        font-weight: 600 !important;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(124,77,255,0.2) !important;
        color: #7C4DFF !important;
    }

    /* Alerts */
    .stAlert {
        border-radius: 10px !important;
    }

    /* Progress bar */
    .stProgress > div > div > div {
        background: linear-gradient(90deg, #7C4DFF, #2979FF) !important;
        border-radius: 10px !important;
    }

    /* Captions */
    .stCaption {
        color: #888 !important;
    }

    /* Dividers */
    hr {
        border-color: rgba(255,255,255,0.06) !important;
        margin: 20px 0 !important;
    }

    /* Metrics */
    [data-testid="stMetric"] {
        background: rgba(255,255,255,0.03) !important;
        border: 1px solid rgba(255,255,255,0.08) !important;
        border-radius: 12px !important;
        padding: 12px !important;
    }

    /* Code blocks */
    code {
        background: rgba(124,77,255,0.1) !important;
        color: #a78bfa !important;
        border-radius: 4px !important;
        padding: 1px 5px !important;
    }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.1); border-radius: 3px; }

    /* Hide Streamlit branding */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Lazy imports (after page config) ───────────────────────────────────────
from database.database import init_db
from workflow.research_graph import ResearchPipeline
from ui.dashboard import (
    render_header, render_search_box, render_full_result
)
import config

# ── Initialize DB ───────────────────────────────────────────────────────────
@st.cache_resource
def _init_database():
    init_db()
    return True

_init_database()

# ── Session state defaults ──────────────────────────────────────────────────
if "research_result" not in st.session_state:
    st.session_state.research_result = None
if "research_history" not in st.session_state:
    st.session_state.research_history = []  # list of {ticker, name, timestamp}
if "analyzing" not in st.session_state:
    st.session_state.analyzing = False
if "last_query" not in st.session_state:
    st.session_state.last_query = ""

# ── Pipeline (cached for session) ───────────────────────────────────────────
@st.cache_resource
def _get_pipeline() -> ResearchPipeline:
    return ResearchPipeline()

if st.sidebar.radio("Workspace", ("Company research", "Quantitative lab")) == "Quantitative lab":
    from ui.quant_dashboard import render_quant_dashboard
    render_quant_dashboard(ResearchPipeline)
    st.stop()

# ── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="font-size:17px; font-weight:700; color:#fff; margin-bottom:4px;">
        📋 Research History
    </div>
    <div style="font-size:12px; color:#666; margin-bottom:16px;">
        Your recent analyses
    </div>
    """, unsafe_allow_html=True)

    history = st.session_state.research_history
    if not history:
        st.caption("No research history yet. Analyze a company to begin.")
    else:
        for item in reversed(history[-10:]):
            ts = item.get("timestamp", "")[:16].replace("T", " ")
            if st.button(
                f"📊 {item['ticker']} — {ts}",
                use_container_width=True,
                key=f"hist_{item['ticker']}_{ts}",
            ):
                st.session_state.last_query = item["ticker"]
                st.rerun()

    st.markdown("---")

    # Config info
    st.markdown("""
    <div style="font-size:12px; color:#555;">
        <div style="margin-bottom:6px;"><strong style="color:#888;">Data:</strong> yfinance + Screener.in</div>
        <div style="margin-bottom:6px;"><strong style="color:#888;">News:</strong> Tavily / DuckDuckGo</div>
        <div style="margin-bottom:6px;"><strong style="color:#888;">Market:</strong> NSE / BSE</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # Scoring weights display
    with st.expander("⚖️ Scoring Weights", expanded=False):
        for agent, weight in config.SCORING_WEIGHTS.items():
            st.markdown(f"**{agent.title()}**: {weight:.0%}")

    st.markdown("---")
    if st.button("🗑️ Clear Cache", use_container_width=True, key="clear_cache"):
        from utils.cache import get_cache
        get_cache().clear()
        st.success("Cache cleared!")

# ── Main content ────────────────────────────────────────────────────────────
render_header()

research_query = st.sidebar.text_input("Research focus (optional)", placeholder="Valuation and peer comparison")
user_input, analyze_clicked = render_search_box()

# Allow re-running from history
if st.session_state.last_query and not user_input:
    user_input = st.session_state.last_query

# ── Quick example chips ─────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center; margin-bottom:20px;">
    <span style="font-size:12px; color:#555; margin-right:8px;">Quick examples:</span>
</div>
""", unsafe_allow_html=True)

chip_cols = st.columns(6)
quick_stocks = ["RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK", "WIPRO"]
for i, stock in enumerate(quick_stocks):
    with chip_cols[i]:
        if st.button(stock, key=f"chip_{stock}", use_container_width=True):
            user_input = stock
            analyze_clicked = True

# ── Analysis trigger ────────────────────────────────────────────────────────
if analyze_clicked and user_input and user_input.strip():
    user_input = user_input.strip()

    # Progress area
    progress_placeholder = st.empty()
    status_placeholder = st.empty()

    progress_bar = progress_placeholder.progress(0)
    current_step = status_placeholder.info("🚀 Starting research pipeline...")

    def _on_progress(step: str, pct: int):
        progress_bar.progress(pct / 100)
        status_placeholder.info(f"🔄 {step}")

    try:
        pipeline = _get_pipeline()
        result = pipeline.run(user_input, progress_callback=_on_progress, research_query=research_query)
        st.session_state.research_result = result

        # Add to history
        if result.get("status") != "failed":
            entry = {
                "ticker": result.get("nse_ticker", user_input),
                "name": result.get("company_name", user_input),
                "timestamp": result.get("research_completed_at", datetime.now().isoformat()),
            }
            # Avoid duplicates
            st.session_state.research_history = [
                h for h in st.session_state.research_history
                if h["ticker"] != entry["ticker"]
            ]
            st.session_state.research_history.append(entry)

        progress_placeholder.empty()
        status_placeholder.empty()

    except Exception as e:
        progress_placeholder.empty()
        status_placeholder.error(f"❌ Unexpected error: {e}")
        st.session_state.research_result = {
            "status": "failed",
            "error": str(e),
            "company_name": user_input,
            "nse_ticker": user_input.upper(),
        }

elif analyze_clicked and not user_input:
    st.warning("Please enter a company name or NSE ticker.")

# ── Render result ────────────────────────────────────────────────────────────
if st.session_state.research_result:
    result = st.session_state.research_result

    # Refresh button
    col_r, col_d = st.columns([1, 5])
    with col_r:
        if st.button("🔄 Re-analyze", key="reanalyze", type="secondary"):
            ticker = result.get("nse_ticker", "")
            if ticker:
                from utils.cache import get_cache
                get_cache().clear()
            st.session_state.research_result = None
            st.rerun()

    render_full_result(result)

else:
    # Landing state — show guide
    st.markdown("---")
    st.markdown("""
    <div style="
        text-align: center;
        padding: 40px 20px;
        color: #555;
    ">
        <div style="font-size: 48px; margin-bottom: 16px;">🔍</div>
        <div style="font-size: 18px; color: #888; font-weight: 600; margin-bottom: 8px;">
            Enter a company above to begin
        </div>
        <div style="font-size: 14px; color: #555; max-width: 520px; margin: 0 auto; line-height: 1.7;">
            The AI research system will analyze the company's fundamentals, financials,
            management commentary, news, valuation, risk, and technical condition —
            then synthesize everything into a clear, evidence-backed research report.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Feature grid
    st.markdown("### 🧠 What this system analyzes")
    feature_cols = st.columns(4)
    features = [
        ("📊", "Fundamental Strength", "Revenue, profit, ROE, ROCE, EPS growth"),
        ("🏦", "Financial Health", "Balance sheet, debt, cash flow, FCF"),
        ("📰", "Latest News", "Recent 2-day news with sentiment analysis"),
        ("👔", "Management", "Commentary, guidance, expansion plans"),
        ("🛡️", "Risk Assessment", "Debt risk, regulatory, geopolitical risks"),
        ("💰", "Valuation", "P/E, P/B vs historical — Attractive/Fair/Expensive"),
        ("📈", "Technical Analysis", "MA50, MA200, RSI, price trend"),
        ("🤖", "ML Quality Score", "Transparent AI financial quality scoring"),
    ]
    for i, (icon, title, desc) in enumerate(features):
        with feature_cols[i % 4]:
            st.markdown(f"""
            <div style="
                background: rgba(255,255,255,0.03);
                border: 1px solid rgba(255,255,255,0.07);
                border-radius: 12px;
                padding: 16px;
                margin-bottom: 12px;
                text-align: center;
            ">
                <div style="font-size: 24px;">{icon}</div>
                <div style="font-size: 13px; font-weight: 700; color: #ccc; margin: 6px 0 4px;">{title}</div>
                <div style="font-size: 11px; color: #666;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")
    st.caption(config.DISCLAIMER)
