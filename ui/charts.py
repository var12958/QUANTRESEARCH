"""
Charts UI components — Plotly charts for financial visualization.
"""
from __future__ import annotations
from typing import Optional

import streamlit as st

try:
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    _PLOTLY_AVAILABLE = True
except ImportError:
    _PLOTLY_AVAILABLE = False

try:
    import pandas as pd
    _PANDAS_AVAILABLE = True
except ImportError:
    _PANDAS_AVAILABLE = False


_CHART_COLORS = {
    "primary": "#7C4DFF",
    "green": "#00C853",
    "red": "#FF5252",
    "yellow": "#FFD600",
    "blue": "#2979FF",
    "bg": "rgba(0,0,0,0)",
    "grid": "rgba(255,255,255,0.05)",
    "text": "#cccccc",
}

_LAYOUT_BASE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color=_CHART_COLORS["text"], family="Inter, sans-serif"),
    margin=dict(l=10, r=10, t=40, b=10),
    xaxis=dict(showgrid=False, color=_CHART_COLORS["text"]),
    yaxis=dict(
        showgrid=True,
        gridcolor=_CHART_COLORS["grid"],
        color=_CHART_COLORS["text"],
    ),
    hovermode="x unified",
)


def _series_to_xy(series: Optional[list]) -> tuple[list, list]:
    """Extract x (periods) and y (values) from a financial series."""
    if not series:
        return [], []
    periods = [str(s.get("period", ""))[:10] for s in series]
    values = [s.get("value") for s in series]
    return periods, values


def render_price_chart(result: dict) -> None:
    """Render 1-year price history with MA50/MA200 overlay."""
    if not _PLOTLY_AVAILABLE or not _PANDAS_AVAILABLE:
        st.info("Plotly/Pandas not installed. Charts unavailable.")
        return

    # Get price history from market provider via agent detail
    # The price_history DataFrame is in the raw data, not serialized in result
    # We'll re-fetch it via service call
    try:
        from services.market_service import MarketService
        ticker = result.get("nse_ticker", "")
        if not ticker:
            return

        market_svc = MarketService()
        price_data = market_svc.get_price_data(ticker)

        if price_data.error or price_data.price_history is None or price_data.price_history.empty:
            st.caption(f"Price chart unavailable: {price_data.error or 'No data'}")
            return

        hist = price_data.price_history.reset_index()
        if "Date" not in hist.columns:
            hist = hist.rename(columns={hist.columns[0]: "Date"})

        fig = go.Figure()

        # Candlestick
        fig.add_trace(go.Scatter(
            x=hist["Date"],
            y=hist["Close"],
            name="Close Price",
            line=dict(color=_CHART_COLORS["primary"], width=2),
            fill="tozeroy",
            fillcolor="rgba(124,77,255,0.07)",
        ))

        # MA50
        if price_data.ma_50:
            close = hist["Close"]
            ma50 = close.rolling(50).mean()
            fig.add_trace(go.Scatter(
                x=hist["Date"],
                y=ma50,
                name="MA 50",
                line=dict(color=_CHART_COLORS["yellow"], width=1.5, dash="dot"),
            ))

        # MA200
        if price_data.ma_200:
            close = hist["Close"]
            ma200 = close.rolling(200).mean()
            fig.add_trace(go.Scatter(
                x=hist["Date"],
                y=ma200,
                name="MA 200",
                line=dict(color=_CHART_COLORS["red"], width=1.5, dash="dash"),
            ))

        current = price_data.current_price
        high52 = price_data.high_52w
        low52 = price_data.low_52w

        title = f"{ticker} — 1 Year Price"
        if current:
            title += f" | ₹{current:,.2f}"

        layout = {**_LAYOUT_BASE}
        layout["title"] = dict(text=title, font=dict(size=14))
        layout["legend"] = dict(
            orientation="h", yanchor="bottom", y=1.02,
            xanchor="right", x=1,
            font=dict(size=11),
        )
        fig.update_layout(**layout)
        st.plotly_chart(fig, use_container_width=True)

    except Exception as e:
        st.caption(f"Price chart error: {e}")


def render_revenue_profit_chart(result: dict) -> None:
    """Render revenue vs profit bar chart."""
    if not _PLOTLY_AVAILABLE:
        return

    agent_detail = result.get("agent_scores_detail", {})
    # We pull the actual data from the financial service to get the series
    try:
        from services.financial_service import FinancialService
        ticker = result.get("nse_ticker", "")
        if not ticker:
            return

        svc = FinancialService()
        data = svc.get_annual_financials(ticker)

        rev_x, rev_y = _series_to_xy(data.revenue)
        prof_x, prof_y = _series_to_xy(data.net_profit)

        if not rev_x and not prof_x:
            st.caption("Revenue/profit chart: data unavailable")
            return

        # Scale to Crores for readability
        def to_cr(vals):
            return [v / 1e7 if v is not None else None for v in vals]

        rev_y_cr = to_cr(rev_y)
        prof_y_cr = to_cr(prof_y)

        fig = make_subplots(specs=[[{"secondary_y": True}]])

        if rev_x:
            fig.add_trace(go.Bar(
                x=rev_x[-6:],
                y=rev_y_cr[-6:],
                name="Revenue (₹ Cr)",
                marker_color=_CHART_COLORS["primary"],
                opacity=0.8,
            ), secondary_y=False)

        if prof_x:
            fig.add_trace(go.Bar(
                x=prof_x[-6:],
                y=prof_y_cr[-6:],
                name="Net Profit (₹ Cr)",
                marker_color=_CHART_COLORS["green"],
                opacity=0.85,
            ), secondary_y=False)

        layout = {**_LAYOUT_BASE}
        layout["title"] = dict(text="Revenue & Net Profit (₹ Crore)", font=dict(size=14))
        layout["barmode"] = "group"
        layout["legend"] = dict(orientation="h", y=1.1)
        fig.update_layout(**layout)
        st.plotly_chart(fig, use_container_width=True)

    except Exception as e:
        st.caption(f"Revenue/profit chart error: {e}")


def render_margin_chart(result: dict) -> None:
    """Render net margin and EBITDA margin trend."""
    if not _PLOTLY_AVAILABLE:
        return

    try:
        from services.financial_service import FinancialService
        ticker = result.get("nse_ticker", "")
        if not ticker:
            return

        svc = FinancialService()
        data = svc.get_annual_financials(ticker)

        net_x, net_y = _series_to_xy(data.net_margin)
        ebt_x, ebt_y = _series_to_xy(data.ebitda_margin)

        if not net_x and not ebt_x:
            return

        fig = go.Figure()

        if net_x:
            fig.add_trace(go.Scatter(
                x=net_x[-6:],
                y=net_y[-6:],
                name="Net Margin %",
                line=dict(color=_CHART_COLORS["green"], width=2),
                mode="lines+markers",
            ))

        if ebt_x:
            fig.add_trace(go.Scatter(
                x=ebt_x[-6:],
                y=ebt_y[-6:],
                name="EBITDA Margin %",
                line=dict(color=_CHART_COLORS["yellow"], width=2),
                mode="lines+markers",
            ))

        layout = {**_LAYOUT_BASE}
        layout["title"] = dict(text="Margin Trends (%)", font=dict(size=14))
        layout["yaxis"]["ticksuffix"] = "%"
        layout["legend"] = dict(orientation="h", y=1.1)
        fig.update_layout(**layout)
        st.plotly_chart(fig, use_container_width=True)

    except Exception as e:
        st.caption(f"Margin chart error: {e}")


def render_radar_chart(result: dict) -> None:
    """Render radar/spider chart of all agent scores."""
    if not _PLOTLY_AVAILABLE:
        return

    agent_scores = result.get("agent_scores", {})
    if not agent_scores:
        return

    labels = {
        "fundamental": "Fundamental",
        "financial":   "Financial",
        "risk":        "Risk Quality",
        "management":  "Management",
        "valuation":   "Valuation",
        "technical":   "Technical",
        "news":        "News",
    }

    categories = []
    values = []
    for key, label in labels.items():
        data = agent_scores.get(key, {})
        score = data.get("score")
        if score is not None:
            categories.append(label)
            values.append(score)

    if len(categories) < 3:
        return

    categories.append(categories[0])
    values.append(values[0])

    fig = go.Figure(go.Scatterpolar(
        r=values,
        theta=categories,
        fill="toself",
        fillcolor="rgba(124,77,255,0.15)",
        line=dict(color=_CHART_COLORS["primary"], width=2),
        marker=dict(color=_CHART_COLORS["primary"], size=6),
        name="Agent Scores",
    ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 10],
                tickfont=dict(color="#888", size=10),
                gridcolor=_CHART_COLORS["grid"],
            ),
            angularaxis=dict(
                tickfont=dict(color=_CHART_COLORS["text"], size=11),
                gridcolor=_CHART_COLORS["grid"],
            ),
            bgcolor="rgba(0,0,0,0)",
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=_CHART_COLORS["text"]),
        margin=dict(l=20, r=20, t=30, b=20),
        showlegend=False,
        title=dict(text="Agent Score Radar", font=dict(size=14)),
    )

    st.plotly_chart(fig, use_container_width=True)
