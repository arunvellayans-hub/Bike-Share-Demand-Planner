"""Compact aligned analytical list for Top 3 predicted peak hours."""

from __future__ import annotations

import html
import re
from typing import Any

import streamlit as st

from app.theme import COLORS


def _clean_peak_text(op_text: str, warning: str | None) -> str:
    """Avoid duplicating the uncertainty warning when it is rendered separately."""
    if not warning:
        return op_text
    cleaned = re.sub(r"\s*Caution\s*\([^)]*\):\s*", " ", op_text).replace(warning, "").strip()
    return cleaned


def render_peaks_section(explanation: dict[str, Any]) -> None:
    """Render Top 3 Predicted Peaks as a compact aligned analytical list."""
    st.markdown('<div class="bsd-section-title">Top 3 Predicted Peak Hours</div>', unsafe_allow_html=True)
    peaks = explanation.get("top_three_peaks", [])

    if not peaks:
        st.info("No available predicted peak hours for this date.")
        return

    rows_html: list[str] = []
    unique_warnings: list[str] = []

    for peak in peaks:
        rank = int(peak.get("rank", 0))
        hr = int(peak.get("hour", 0))
        pred = peak.get("predicted_rentals")
        comp_ref = peak.get("comparable_hour_reference")
        diff = peak.get("difference_vs_comparable")
        warn = peak.get("uncertainty_warning")
        if warn and str(warn) not in unique_warnings:
            unique_warnings.append(str(warn))

        op_text = html.escape(_clean_peak_text(str(peak.get("operator_explanation", "")), warn))
        pred_str = f"{pred:,.0f} rentals" if pred is not None else "Unavailable"
        if diff is not None and comp_ref is not None:
            sign = "+" if diff >= 0 else ""
            comp_str = f"{sign}{diff:,.0f} vs. {comp_ref:,.0f} comparable avg"
        else:
            comp_str = "Comparable hour unavailable"

        # Single-line HTML avoids CommonMark 4-space-indent code-block parsing
        row_html = (
            f'<div class="bsd-peak-row">'
            f'<div>'
            f'<div style="font-size:12px;font-weight:700;color:{COLORS["teal"]};">Peak #{rank}</div>'
            f'<div style="font-size:15px;font-weight:600;color:{COLORS["ink"]};font-variant-numeric:tabular-nums;">{hr:02d}:00</div>'
            f'</div>'
            f'<div>'
            f'<div style="font-size:15px;font-weight:700;color:{COLORS["ink"]};font-variant-numeric:tabular-nums;">{html.escape(pred_str)}</div>'
            f'<div style="font-size:12px;color:{COLORS["muted_dark"]};margin-top:2px;">{html.escape(comp_str)}</div>'
            f'</div>'
            f'<div style="font-size:13px;color:{COLORS["ink"]};line-height:1.5;">{op_text}</div>'
            f'</div>'
        )
        rows_html.append(row_html)

    warnings_html = ""
    if unique_warnings:
        warn_items = " ".join(html.escape(w) for w in unique_warnings)
        warnings_html = (
            f'<div style="margin-top:10px;padding:8px 10px;border-radius:4px;'
            f'background:{COLORS["amber_bg"]};color:{COLORS["amber"]};'
            f'border:1px solid {COLORS["border"]};font-size:12.5px;line-height:1.45;">'
            f'<strong>Peak Uncertainty Note:</strong> {warn_items}'
            f'</div>'
        )

    st.markdown(
        f'<div class="bsd-surface">{"".join(rows_html)}{warnings_html}</div>',
        unsafe_allow_html=True,
    )
