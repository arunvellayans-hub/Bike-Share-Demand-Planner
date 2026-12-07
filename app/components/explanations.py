"""Layered forecast explanation: plain-language summary -> drivers -> chart -> technical audit."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.theme import COLORS

MODEL_DRIVER_CONTEXT: dict[str, tuple[str, str]] = {
    "lightgbm": (
        "Influential Model Factors (Native TreeSHAP Contributions)",
        "TreeSHAP contributions sum across the 24 hours to the raw LightGBM prediction relative to the model's internal training expected-value baseline (separate from the comparable historical average).",
    ),
    "seasonal_naive": (
        "Influential Reference Factors (7-Day Lagged Observations)",
        "Seasonal Naive repeats observed ridership from 168 hours (7 days) earlier; no learned feature weights are used.",
    ),
    "holt_winters": (
        "Influential State-Space Components (Level, Trend & Weekly Seasonal)",
        "Additive Holt-Winters decomposes the forecast into filtered level, trend, and 168-hour seasonal state components.",
    ),
}


def _wrap_label(label: str, max_len: int = 30) -> str:
    if len(label) <= max_len:
        return label
    words = label.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > max_len:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return "<br>".join(lines)


def render_explanation_section(
    hourly_df: pd.DataFrame,
    explanation: dict[str, Any],
) -> None:
    """Render explanation in strict hierarchy: prose -> factors -> chart -> expandable audit."""
    st.markdown('<div class="bsd-section-title">Forecast Explanation</div>', unsafe_allow_html=True)

    daily = explanation.get("daily_explanation", {})
    model_id = str(explanation.get("model_identifier", "lightgbm"))
    op_summary = html.escape(str(daily.get("operator_summary", "No explanation summary available.")))
    main_factors = daily.get("main_factors", []) or []

    # 1. Plain-language explanation first (full width)
    st.markdown(
        f"""
        <div class="bsd-surface" style="margin-bottom:12px;">
            <div class="bsd-kicker">Plain-Language Summary</div>
            <div style="font-size:14px;color:{COLORS["ink"]};line-height:1.6;margin-top:4px;">
                {op_summary}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. Influential model-grounded factors (concise list)
    factor_title, factor_caption = MODEL_DRIVER_CONTEXT.get(
        model_id,
        ("Influential Model Factors", "Model-grounded factor decomposition from the explanation artifact."),
    )
    attr_baseline = daily.get("model_attribution_baseline")
    comp_ref_total = daily.get("comparable_reference_total")
    matched_hrs = daily.get("matched_hours_count")
    if model_id == "lightgbm" and attr_baseline is not None and comp_ref_total is not None:
        factor_caption = (
            f"{factor_caption} Internal training baseline: {float(attr_baseline):,.0f} rentals; "
            f"comparable historical average ({matched_hrs or 24} hrs): {float(comp_ref_total):,.0f} rentals."
        )
    if main_factors:
        factor_items_html = []
        for f in main_factors:
            lbl = html.escape(str(f.get("display_label", f.get("internal_key", ""))))
            val = float(f.get("effect_value", 0.0))
            val_color = COLORS["teal"] if val >= 0 else COLORS["red"]
            factor_items_html.append(
                f'<div style="display:flex;justify-content:space-between;gap:12px;padding:6px 0;'
                f'border-bottom:1px solid {COLORS["border"]};font-size:13px;">'
                f'<span style="color:{COLORS["ink"]};">{lbl}</span>'
                f'<span style="font-weight:600;color:{val_color};font-variant-numeric:tabular-nums;white-space:nowrap;">{val:+,.0f} rentals</span>'
                f'</div>'
            )
        st.markdown(
            f"""
            <div class="bsd-surface" style="margin-bottom:12px;">
                <div class="bsd-kicker">{html.escape(factor_title)}</div>
                <div style="font-size:12.5px;color:{COLORS["muted_dark"]};margin-bottom:8px;">{html.escape(factor_caption)}</div>
                <div>{"".join(factor_items_html)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 3. Technical contribution visualisation (full width so narrow viewports never squeeze)
        st.markdown(
            f'<div class="bsd-kicker" style="margin-top:4px;margin-bottom:4px;">Technical Contribution Chart</div>',
            unsafe_allow_html=True,
        )
        rev_factors = list(reversed(main_factors))
        full_labels = [str(f.get("display_label", f.get("internal_key", ""))) for f in rev_factors]
        short_labels = [_wrap_label(lbl, 30) for lbl in full_labels]
        vals = [float(f.get("effect_value", 0.0)) for f in rev_factors]
        bar_colors = [COLORS["teal"] if v >= 0 else COLORS["red"] for v in vals]

        min_v = min(vals + [0.0])
        max_v = max(vals + [0.0])
        span = max(max_v - min_v, 1.0)
        x_min = min_v - (0.28 * span if min_v < 0 else 0.06 * span)
        x_max = max_v + (0.24 * span if max_v > 0 else 0.06 * span)

        fig = go.Figure(
            go.Bar(
                x=vals,
                y=short_labels,
                orientation="h",
                marker_color=bar_colors,
                text=[f"{v:+,.0f}" for v in vals],
                textposition="outside",
                textfont=dict(size=11.5, color=COLORS["ink"]),
                cliponaxis=False,
                customdata=full_labels,
                hovertemplate="<b>%{customdata}</b><br>Contribution: %{x:+,.1f} rentals<extra></extra>",
            )
        )
        fig.update_layout(
            height=max(190, 40 * len(vals) + 46),
            margin=dict(l=8, r=28, t=10, b=10),
            paper_bgcolor=COLORS["surface"],
            plot_bgcolor=COLORS["surface"],
            font=dict(family="Inter, Segoe UI, sans-serif", size=12, color=COLORS["ink"]),
            xaxis=dict(
                zeroline=True,
                zerolinecolor=COLORS["border_strong"],
                showgrid=True,
                gridcolor="#F1F5F9",
                range=[x_min, x_max],
                tickfont=dict(color=COLORS["muted_dark"], size=11),
                title=dict(text="Daily Contribution (rentals)", font=dict(color=COLORS["muted_dark"], size=11.5)),
            ),
            yaxis=dict(
                title=None,
                automargin=True,
                tickfont=dict(color=COLORS["ink"], size=11.5),
            ),
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    else:
        st.caption("No factor decomposition available for this model/date.")

    # 4. Detailed technical information in progressive-disclosure expander
    with st.expander("Hourly Forecast Table, Raw vs. Display Values & Reconciliation Audit"):
        table_df = pd.DataFrame(
            {
                "Hour": hourly_df["hour_label"],
                "Display Prediction": hourly_df["display_prediction"].map(
                    lambda v: "Unavailable" if pd.isna(v) else f"{v:,.1f}"
                ),
                "Raw Prediction": hourly_df["raw_prediction"].map(
                    lambda v: "Unavailable" if pd.isna(v) else f"{v:,.2f}"
                ),
                "Status": hourly_df["display_status"],
                "Observed Actual": hourly_df["actual"].map(
                    lambda v: "Missing" if pd.isna(v) else f"{v:,.0f}"
                ),
                "Comparable Mean": hourly_df["comparable_mean"].map(
                    lambda v: "Unavailable" if pd.isna(v) else f"{v:,.1f}"
                ),
            }
        )
        st.dataframe(table_df, use_container_width=True, hide_index=True)

        recon = explanation.get("reconciliation", {})
        limitations = explanation.get("model_limitations", []) or []
        recon_text = (
            f"Reconciliation method: {recon.get('method', 'N/A')} | "
            f"Reconciled against raw prediction: {recon.get('reconciled', 'N/A')} | "
            f"Max abs diff: {recon.get('max_abs_difference', 'N/A')}"
        )
        st.caption(recon_text)
        for lim in limitations:
            st.caption(f"Model note: {lim}")
