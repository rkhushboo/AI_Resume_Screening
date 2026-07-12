"""Streamlit UI helpers for the ATS-style resume dashboard.

This module contains presentation-focused helpers so the app entrypoint stays
focused on orchestration and business logic.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def render_metric_card(title: str, value: str, icon: str = "📊") -> None:
    """Render a polished metric card with an icon and value."""
    with st.container():
        st.markdown(
            f"""
            <div style="background:#111827;padding:16px 18px;border-radius:14px;border:1px solid #374151;margin-bottom:12px;">
            <div style="font-size:0.9rem;color:#9ca3af;">{icon} {title}</div>
            <div style="font-size:1.55rem;font-weight:700;color:#f9fafb;margin-top:6px;">{value}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_status_badge(text: str, tone: str = "info") -> str:
    """Return HTML for a simple status badge."""
    colors = {
        "info": "#2563eb",
        "success": "#16a34a",
        "warning": "#d97706",
        "danger": "#dc2626",
    }
    color = colors.get(tone, colors["info"])
    return f"<span style='background:{color};color:white;padding:4px 8px;border-radius:999px;font-size:0.8rem;font-weight:600;'>{text}</span>"


def render_score_progress(label: str, score: int, width: int = 100) -> None:
    """Render a progress bar with a label and score."""
    st.markdown(f"**{label}**")
    st.progress(min(max(score, 0), 100) / 100.0)
    st.caption(f"{score}/100")


def render_tags(values: Sequence[str], tone: str = "success") -> None:
    """Render chips for a list of strings."""
    if not values:
        st.caption("None identified")
        return
    colors = {
        "success": "#16a34a",
        "danger": "#dc2626",
        "info": "#2563eb",
    }
    color = colors.get(tone, colors["info"])
    chips = " ".join(
        [f"<span style='background:{color};color:white;padding:4px 8px;border-radius:999px;font-size:0.8rem;margin-right:6px;'>{value}</span>" for value in values]
    )
    st.markdown(chips, unsafe_allow_html=True)


def render_radar_chart(scores: Dict[str, int]) -> Any:
    """Render a radar chart for key evaluation areas."""
    categories = ["Skill", "Experience", "Education", "Projects", "ATS"]
    values = [scores.get("skill", 0), scores.get("experience", 0), scores.get("education", 0), scores.get("projects", 0), scores.get("ats", 0)]
    fig = go.Figure(
        data=go.Scatterpolar(
            r=values + [values[0]],
            theta=categories + [categories[0]],
            fill="toself",
            line_color="#2563eb",
            marker_color="#60a5fa",
        )
    )
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        showlegend=False,
        margin=dict(l=30, r=30, t=30, b=30),
        template="plotly_dark",
    )
    return fig


def render_bar_chart(labels: Sequence[str], values: Sequence[int]) -> Any:
    """Render a bar chart for score comparison."""
    fig = go.Figure(data=[go.Bar(x=list(labels), y=list(values), marker_color="#2563eb")])
    fig.update_layout(template="plotly_dark", margin=dict(l=20, r=20, t=20, b=20))
    return fig


def render_comparison_table(results: Sequence[Dict[str, Any]]) -> None:
    """Render a sortable comparison table for multiple resumes."""
    if not results:
        st.info("No evaluations available yet.")
        return

    df = pd.DataFrame(results)
    st.dataframe(
        df.style.highlight_max(subset=["Overall Match", "ATS Score"], color="#16a34a"),
        use_container_width=True,
    )
