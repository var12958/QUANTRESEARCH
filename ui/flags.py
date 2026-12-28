"""
Green / Red Flag UI components for Streamlit.
"""
from __future__ import annotations
import streamlit as st


def render_flags(result: dict) -> None:
    """Render green and red flag sections side by side."""
    green_flags = result.get("green_flags", [])
    red_flags = result.get("red_flags", [])

    if not green_flags and not red_flags:
        st.info("No specific flags were detected for this company.")
        return

    col_green, col_red = st.columns(2)

    with col_green:
        st.markdown(f"### 🟢 Green Flags ({len(green_flags)})")
        if not green_flags:
            st.caption("No green flags detected.")
        for flag in sorted(green_flags, key=lambda x: {"high": 0, "medium": 1, "low": 2}.get(x.get("importance", "low"), 2)):
            _render_flag_card(flag, "green")

    with col_red:
        st.markdown(f"### 🔴 Red Flags ({len(red_flags)})")
        if not red_flags:
            st.caption("No red flags detected.")
        for flag in sorted(red_flags, key=lambda x: {"high": 0, "medium": 1, "low": 2}.get(x.get("importance", "low"), 2)):
            _render_flag_card(flag, "red")


def _render_flag_card(flag: dict, flag_type: str) -> None:
    """Render a single flag card with expandable detail."""
    title = flag.get("title", "Unknown")
    reason = flag.get("reason", "")
    evidence = flag.get("evidence", "")
    source = flag.get("source", "")
    source_url = flag.get("source_url", "")
    confidence = flag.get("confidence", 0)
    agent_name = flag.get("agent_name", "")
    importance = flag.get("importance", "medium")
    detected_at = flag.get("detected_at", "")

    if flag_type == "green":
        border_color = "#00C853"
        bg_color = "rgba(0, 200, 83, 0.06)"
        icon = "✅"
    else:
        border_color = "#FF5252"
        bg_color = "rgba(255, 82, 82, 0.06)"
        icon = "⚠️"

    importance_badge = {
        "high": "🔴 High",
        "medium": "🟡 Medium",
        "low": "⚪ Low",
    }.get(importance, "⚪")

    st.markdown(f"""
    <div style="
        background: {bg_color};
        border-left: 3px solid {border_color};
        border-radius: 8px;
        padding: 12px 14px;
        margin-bottom: 10px;
    ">
        <div style="font-weight: 600; font-size: 14px; color: #eee; margin-bottom: 4px;">
            {icon} {title}
        </div>
        <div style="font-size: 11px; color: #888;">
            Importance: {importance_badge} &nbsp;|&nbsp; Confidence: {confidence:.0%}
        </div>
    </div>
    """, unsafe_allow_html=True)

    with st.expander(f"Why was this flag detected?", expanded=False):
        if reason:
            st.markdown(f"**Explanation:**\n\n{reason}")
        if evidence:
            st.markdown(f"**Evidence:** `{evidence}`")
        if source:
            if source_url:
                st.markdown(f"**Source:** [{source}]({source_url})")
            else:
                st.markdown(f"**Source:** {source}")
        if agent_name:
            st.caption(f"Detected by: {agent_name} agent")
        if detected_at:
            st.caption(f"Detected at: {detected_at[:19]}")


def render_news_section(result: dict) -> None:
    """Render the recent news section."""
    news_items = result.get("news_items", [])
    latest_date = result.get("latest_news_date", "N/A")

    st.subheader(f"📰 Recent News")
    st.caption(f"Latest news checked: **{latest_date}**")

    if not news_items:
        st.info("No recent news articles were found for this company.")
        return

    news_agent_result = result.get("agent_scores_detail", {}).get("news", {})
    overall_sentiment = news_agent_result.get("overall_sentiment", "Neutral")
    key_developments = news_agent_result.get("key_developments", "")

    sentiment_color = {
        "Positive": "#00C853",
        "Neutral": "#888",
        "Negative": "#FF5252",
    }.get(overall_sentiment, "#888")

    st.markdown(f"""
    <div style="
        display: inline-block;
        background: rgba(255,255,255,0.05);
        border-radius: 20px;
        padding: 4px 14px;
        font-size: 13px;
        color: {sentiment_color};
        border: 1px solid {sentiment_color}40;
        margin-bottom: 12px;
    ">
        Overall News Sentiment: {overall_sentiment}
    </div>
    """, unsafe_allow_html=True)

    if key_developments:
        st.markdown(f"**Key Developments:** {key_developments}")

    for item in news_items[:8]:
        headline = item.get("headline", "")
        summary = item.get("summary", "")
        source = item.get("source", "")
        date = item.get("date", item.get("published_date", ""))
        url = item.get("url", "")
        sentiment = item.get("sentiment", "Neutral")
        importance = item.get("importance", "")

        s_color = {"Positive": "#00C853", "Neutral": "#888", "Negative": "#FF5252"}.get(sentiment, "#888")
        s_icon = {"Positive": "📈", "Neutral": "➡️", "Negative": "📉"}.get(sentiment, "➡️")

        with st.expander(f"{s_icon} {headline[:100]}", expanded=False):
            if summary:
                st.markdown(summary)
            meta_parts = []
            if source:
                if url:
                    meta_parts.append(f"[{source}]({url})")
                else:
                    meta_parts.append(source)
            if date:
                meta_parts.append(f"📅 {date}")
            if sentiment:
                meta_parts.append(f"Sentiment: <span style='color:{s_color}'>{sentiment}</span>")
            if importance:
                meta_parts.append(f"Importance: {importance}")
            st.markdown(" &nbsp;|&nbsp; ".join(meta_parts), unsafe_allow_html=True)
