"""Reliability assessment and operational heuristic recommendation component."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from app.theme import COLORS, reliability_badge_colors, render_pill


def render_reliability_and_recommendation(explanation: dict[str, Any]) -> None:
    """Render reliability reasons and operational heuristic using responsive CSS Grid."""
    st.markdown(
        '<div class="bsd-section-title">Reliability Assessment & Operational Guidance</div>',
        unsafe_allow_html=True,
    )

    rel = explanation.get("reliability", {})
    rel_status = str(rel.get("status", "Unknown"))
    reasons = rel.get("reasons", []) or []
    daily = explanation.get("daily_explanation", {})
    rec_text = html.escape(str(daily.get("operator_recommendation", "")))

    fg, bg = reliability_badge_colors(rel_status)
    status_pill = render_pill(rel_status, fg, bg)
    heuristic_pill = render_pill("Operational Heuristic (Non-Model Output)", COLORS["blue"], COLORS["neutral_bg"])

    reasons_html = "".join(
        f'<li style="margin-bottom:4px;">{html.escape(str(r))}</li>' for r in reasons
    )

    st.markdown(
        f"""
        <div class="bsd-two-col-grid">
            <div class="bsd-surface">
                <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:6px;margin-bottom:8px;">
                    <span class="bsd-kicker" style="margin:0;">Reliability Checks</span>
                    {status_pill}
                </div>
                <ul style="margin:0 0 8px 18px;padding:0;font-size:13px;color:{COLORS["ink"]};line-height:1.5;">
                    {reasons_html}
                </ul>
                <div style="font-size:12px;color:{COLORS["muted"]};">
                    Rule-based diagnostic based on lag/history completeness and comparable-day count; not a calibrated prediction interval.
                </div>
            </div>
            <div class="bsd-surface">
                <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:6px;margin-bottom:8px;">
                    <span class="bsd-kicker" style="margin:0;">Staffing &amp; Rebalancing Note</span>
                    {heuristic_pill}
                </div>
                <div style="font-size:13px;color:{COLORS["ink"]};line-height:1.55;">
                    {rec_text}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
