"""Sidebar navigation and frozen artifact scope notice."""

from __future__ import annotations

import streamlit as st

from app.theme import COLORS

NAV_ITEMS = [
    "Daily Planning",
    "Model Performance",
    "Trust & Methodology",
]


def render_sidebar(selected_model_id: str) -> str:
    """Render clean enterprise sidebar navigation and return active page name."""
    with st.sidebar:
        st.markdown(
            f"""
            <div style="padding: 4px 0 12px 0; border-bottom: 1px solid {COLORS["border"]}; margin-bottom: 12px;">
                <div style="font-size:15px;font-weight:700;color:{COLORS["ink"]};letter-spacing:-0.01em;">
                    Bike-Share Demand Planner
                </div>
                <div style="font-size:12px;color:{COLORS["muted"]};margin-top:2px;">
                    24-Hour Operational Forecast
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Navigation",
            options=NAV_ITEMS,
            index=0,
            label_visibility="collapsed",
        )

        st.markdown(f'<div class="bsd-divider"></div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div style="font-size:12px;color:{COLORS["muted"]};line-height:1.55;">
                <div style="font-weight:600;color:{COLORS["ink"]};margin-bottom:4px;">Artifact Scope</div>
                <div>Selected model: <strong style="color:{COLORS["ink"]};">{selected_model_id}</strong></div>
                <div>Horizon: 24 hours (00:00-23:00)</div>
                <div>Execution: Offline frozen artifacts</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    return str(page)
