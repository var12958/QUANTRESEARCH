"""
Score card UI components for Streamlit.
Renders the overall score, per-agent scores, and the ML quality panel.
"""
from __future__ import annotations
import streamlit as st
import config


def render_overall_score(result: dict) -> None:
    """Renders the hero score card with the final investment score."""
    final_score = result.get("final_score")
    score_label = result.get("score_label", "Unknown")
    score_emoji = result.get("score_emoji", "⚪")
    confidence = result.get("research_confidence", 0)

    if final_score is None:
        st.error("⚠️ Score could not be calculated.")
        return

    # Color based on score
    if final_score >= 7.0:
        score_color = "#00C853"
        bg_color = "rgba(0,200,83,0.08)"
        border_color = "rgba(0,200,83,0.3)"
    elif final_score >= 5.0:
        score_color = "#FFD600"
        bg_color = "rgba(255,214,0,0.08)"
        border_color = "rgba(255,214,0,0.3)"
    else:
        score_color = "#FF5252"
        bg_color = "rgba(255,82,82,0.08)"
        border_color = "rgba(255,82,82,0.3)"

    # Render hero score
    st.markdown(f"""
    <div style="
        background: {bg_color};
        border: 1.5px solid {border_color};
        border-radius: 20px;
        padding: 36px 24px;
        text-align: center;
        margin-bottom: 24px;
    ">
        <div style="font-size: 14px; color: #aaa; letter-spacing: 2px; text-transform: uppercase; margin-bottom: 8px;">
            OVERALL INVESTMENT QUALITY SCORE
        </div>
        <div style="font-size: 80px; font-weight: 800; color: {score_color}; line-height: 1; margin: 8px 0;">
            {final_score:.1f}
        </div>
        <div style="font-size: 18px; color: #ccc; margin-bottom: 4px;">
            out of 10
        </div>
        <div style="font-size: 28px; font-weight: 700; color: {score_color}; margin: 12px 0;">
            {score_emoji} {score_label}
        </div>
        <div style="margin-top: 16px;">
            <span style="
                background: rgba(255,255,255,0.05);
                border: 1px solid rgba(255,255,255,0.1);
                border-radius: 20px;
                padding: 4px 16px;
                font-size: 13px;
                color: #aaa;
            ">
                Research Confidence: {confidence}%
            </span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Safety disclaimer
    st.caption(
        "ℹ️ This score reflects analytical findings based on available data — "
        "it is **not a buy/sell recommendation** and does **not guarantee returns**."
    )


def render_agent_score_grid(result: dict) -> None:
    """Renders per-agent scores in a responsive grid."""
    agent_scores = result.get("agent_scores", {})
    if not agent_scores:
        return

    agent_display_names = {
        "fundamental": ("📊", "Fundamental Strength"),
        "financial":   ("🏦", "Financial Health"),
        "risk":        ("🛡️", "Risk Quality"),
        "management":  ("👔", "Management"),
        "valuation":   ("💰", "Valuation"),
        "technical":   ("📈", "Technical"),
        "news":        ("📰", "Recent News"),
    }

    st.subheader("Agent Scores")

    cols = st.columns(4)
    for i, (agent_key, info) in enumerate(agent_display_names.items()):
        emoji, display_name = info
        agent_data = agent_scores.get(agent_key, {})
        score = agent_data.get("score")
        status = agent_data.get("status", "unknown")
        weight = agent_data.get("weight", 0)
        reasoning = agent_data.get("reasoning", "")

        col = cols[i % 4]
        with col:
            _render_agent_card(
                emoji=emoji,
                name=display_name,
                score=score,
                status=status,
                weight=weight,
                reasoning=reasoning,
                agent_key=agent_key,
                agent_scores=result.get("agent_scores_detail", {}),
            )


def _render_agent_card(emoji, name, score, status, weight, reasoning, agent_key, agent_scores):
    """Render a single agent score card."""
    if score is None or status == "failed":
        score_display = "N/A"
        bar_pct = 0
        card_color = "#444"
        text_color = "#888"
    else:
        score_display = f"{score:.1f}"
        bar_pct = int(score * 10)
        if score >= 7.0:
            card_color = "#00C853"
            text_color = "#00C853"
        elif score >= 5.0:
            card_color = "#FFD600"
            text_color = "#FFD600"
        else:
            card_color = "#FF5252"
            text_color = "#FF5252"

    st.markdown(f"""
    <div style="
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 14px;
        padding: 16px;
        margin-bottom: 12px;
        text-align: center;
    ">
        <div style="font-size: 24px;">{emoji}</div>
        <div style="font-size: 11px; color: #888; margin: 4px 0; text-transform: uppercase; letter-spacing: 1px;">
            {name}
        </div>
        <div style="font-size: 32px; font-weight: 800; color: {text_color}; line-height: 1.2;">
            {score_display}
        </div>
        <div style="font-size: 10px; color: #666; margin-top: 2px;">
            Weight: {weight:.0%}
        </div>
        <div style="
            background: rgba(255,255,255,0.05);
            border-radius: 4px;
            height: 4px;
            margin-top: 10px;
            overflow: hidden;
        ">
            <div style="
                background: {card_color};
                height: 100%;
                width: {bar_pct}%;
                border-radius: 4px;
                transition: width 0.5s ease;
            "></div>
        </div>
        {"<div style='font-size:10px;color:#FF5252;margin-top:4px;'>⚠️ Data unavailable</div>" if status == "failed" else ""}
    </div>
    """, unsafe_allow_html=True)

    # Expandable reasoning
    if reasoning and status != "failed":
        with st.expander(f"Why {score_display}?", expanded=False):
            st.caption(reasoning)
            # Show strengths/concerns from that agent
            detail = agent_scores.get(agent_key, {})
            strengths = detail.get("strengths", [])
            concerns = detail.get("concerns", [])
            if strengths:
                st.markdown("**✅ Strengths:**")
                for s in strengths[:3]:
                    st.markdown(f"- {s}")
            if concerns:
                st.markdown("**⚠️ Concerns:**")
                for c in concerns[:3]:
                    st.markdown(f"- {c}")


def render_ml_panel(ml_result: dict) -> None:
    """Renders the ML Financial Quality Score panel."""
    if not ml_result or ml_result.get("ml_score") is None:
        return

    score = ml_result["ml_score"]
    confidence = ml_result.get("confidence", 0)
    method = ml_result.get("method", "unknown")
    notes = ml_result.get("notes", "")
    feature_values = ml_result.get("feature_values", {})
    feature_importance = ml_result.get("feature_importance", {})

    with st.expander("🤖 ML Financial Quality Assessment", expanded=False):
        col1, col2 = st.columns([1, 2])
        with col1:
            color = "#00C853" if score >= 7 else ("#FFD600" if score >= 5 else "#FF5252")
            st.markdown(f"""
            <div style="text-align:center; padding: 20px;">
                <div style="font-size: 48px; font-weight: 800; color: {color};">{score:.1f}</div>
                <div style="color: #888; font-size: 12px;">/ 10 Quality Score</div>
                <div style="color: #666; font-size: 11px; margin-top: 8px;">
                    Confidence: {confidence:.0%} | {method}
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.caption(notes)
            st.caption(
                "ℹ️ This ML score is based on quantitative financial features. "
                "Higher = stronger financial quality. It complements but does not replace the overall score."
            )
            if feature_values:
                feature_display = {
                    "revenue_growth_pct": "Revenue Growth (%)",
                    "profit_growth_pct": "Profit Growth (%)",
                    "net_margin_latest": "Net Margin (%)",
                    "roe_latest": "Return on Equity (%)",
                    "roce_latest": "Return on Capital Employed (%)",
                    "debt_to_equity": "Debt-to-Equity Ratio",
                    "fcf_positive": "Free Cash Flow Positive",
                }
                st.markdown("**Key features used:**")
                rows = []
                for key, label in feature_display.items():
                    val = feature_values.get(key)
                    imp = feature_importance.get(key, 0)
                    if val is not None:
                        rows.append(f"- **{label}**: `{val:.2f}` (importance: {imp:.0%})")
                st.markdown("\n".join(rows[:5]))
