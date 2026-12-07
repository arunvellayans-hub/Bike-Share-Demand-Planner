"""Model Performance page: validation selection, holdout test comparison, and daily error trends."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.data_loader import (
    MODEL_DISPLAY_NAMES,
    load_selection_report,
    load_split_comparison,
    load_split_daily_errors,
    load_tuning_tables,
)
from app.theme import COLORS, render_pill


def render_model_performance_page() -> None:
    """Render the complete Model Performance page from frozen selection & metric artifacts."""
    st.markdown(
        f"""
        <div style="margin-bottom: 10px;">
            <h1 style="font-size:24px;font-weight:700;color:{COLORS["ink"]};margin:0;letter-spacing:-0.02em;">
                Model Performance
            </h1>
            <div style="font-size:13px;color:{COLORS["muted"]};margin-top:2px;">
                Validation-only model selection, holdout test evaluation, and daily error behavior across candidate models.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_split, col_subset = st.columns([1.2, 1.0], gap="medium")
    with col_split:
        split_choice = st.selectbox(
            "Evaluation Split",
            options=["validation", "test"],
            index=0,
            format_func=lambda s: (
                "Validation (2012-11-06 to 2012-12-03 · Selection Split)"
                if s == "validation"
                else "Holdout Test (2012-12-04 to 2012-12-31 · Final Evaluation)"
            ),
        )
    with col_subset:
        subset_choice = st.selectbox(
            "Evaluation Basis",
            options=["common", "full"],
            index=0,
            format_func=lambda b: (
                "Common Subset (Aligned Evaluable Hours)"
                if b == "common"
                else "Full Split Coverage (Per-Model Evaluable Hours)"
            ),
        )

    selection = load_selection_report()
    comp_df = load_split_comparison(split_choice)
    daily_err_df = load_split_daily_errors(split_choice)
    lgb_tuning_df, hw_tuning_df = load_tuning_tables()

    mae_col = "common_mae" if subset_choice == "common" else "mae"
    rmse_col = "common_rmse" if subset_choice == "common" else "rmse"
    peak_col = "common_peak_hour_mae" if subset_choice == "common" else "peak_hour_mae"

    lgb_row = comp_df.loc[comp_df["model"] == "lightgbm"].iloc[0]
    sn_row = comp_df.loc[comp_df["model"] == "seasonal_naive"].iloc[0]
    hw_row = comp_df.loc[comp_df["model"] == "holt_winters"].iloc[0]

    lgb_mae = float(lgb_row[mae_col])
    sn_mae = float(sn_row[mae_col])
    hw_mae = float(hw_row[mae_col])
    red_vs_sn = ((sn_mae - lgb_mae) / sn_mae) * 100.0 if sn_mae > 0 else 0.0
    red_vs_hw = ((hw_mae - lgb_mae) / hw_mae) * 100.0 if hw_mae > 0 else 0.0

    eval_count = int(lgb_row["common_subset_count"]) if subset_choice == "common" else int(lgb_row["evaluable_count"])
    split_pill = render_pill(
        "Validation-Only Selection" if split_choice == "validation" else "Frozen Holdout Test",
        COLORS["green"] if split_choice == "validation" else COLORS["blue"],
        COLORS["green_bg"] if split_choice == "validation" else COLORS["neutral_bg"],
    )

    summary_html = (
        f'<div class="bsd-surface" style="margin:6px 0 10px 0;">'
        f'<div class="bsd-editorial-primary">'
        f'<div><div class="bsd-kicker">Selected Model</div>'
        f'<div class="bsd-primary-val">LightGBM (Config C)</div>'
        f'<div class="bsd-sub">Selected strictly on validation MAE; frozen before test reporting</div></div>'
        f'<div><div class="bsd-kicker">Selected Model MAE</div>'
        f'<div class="bsd-primary-val">{lgb_mae:.2f} rentals/hr</div>'
        f'<div class="bsd-sub">Across n={eval_count} aligned hours ({split_choice})</div></div>'
        f'<div><div class="bsd-kicker">Error Reduction vs. Baselines</div>'
        f'<div class="bsd-primary-val">-{red_vs_sn:.1f}% vs. Naive</div>'
        f'<div class="bsd-sub">-{red_vs_hw:.1f}% vs. Holt-Winters ({hw_mae:.2f} MAE)</div></div>'
        f'</div>'
        f'<div class="bsd-editorial-secondary">'
        f'<span><strong style="color:{COLORS["ink"]};">Protocol:</strong> {split_pill}</span>'
        f'<span><strong style="color:{COLORS["ink"]};">LightGBM coverage:</strong> <span class="bsd-tabular">{float(lgb_row["prediction_coverage"])*100:.1f}%</span></span>'
        f'<span><strong style="color:{COLORS["ink"]};">Seasonal Naive coverage:</strong> <span class="bsd-tabular">{float(sn_row["prediction_coverage"])*100:.1f}%</span></span>'
        f'<span><strong style="color:{COLORS["ink"]};">Runtime:</strong> LightGBM <span class="bsd-tabular">{float(lgb_row["runtime_seconds"]):.2f}s</span> vs. Holt-Winters <span class="bsd-tabular">{float(hw_row["runtime_seconds"]):.1f}s</span></span>'
        f'</div>'
        f'</div>'
    )
    st.markdown(summary_html, unsafe_allow_html=True)

    # 1. Comparison table
    st.markdown('<div class="bsd-section-title">Candidate Model Comparison</div>', unsafe_allow_html=True)
    display_table = pd.DataFrame(
        {
            "Model": comp_df["model"].map(lambda m: MODEL_DISPLAY_NAMES.get(m, m)),
            "MAE": comp_df[mae_col].map(lambda v: f"{float(v):.2f}"),
            "RMSE": comp_df[rmse_col].map(lambda v: f"{float(v):.2f}"),
            "Peak-Hour MAE": comp_df[peak_col].map(lambda v: f"{float(v):.2f}"),
            "Prediction Coverage": comp_df["prediction_coverage"].map(lambda v: f"{float(v)*100:.2f}%"),
            "Evaluation Coverage": comp_df["evaluation_coverage"].map(lambda v: f"{float(v)*100:.2f}%"),
            "Runtime (s)": comp_df["runtime_seconds"].map(lambda v: f"{float(v):.2f}"),
            "Selected": comp_df["selected"].map(lambda s: "Yes" if bool(s) else "No"),
        }
    )
    st.dataframe(display_table, use_container_width=True, hide_index=True)
    st.caption(
        "Runtime definition: LightGBM test runtime (0.01s) is inference-only on the pre-fitted model (validation 0.49s includes training); "
        "Holt-Winters runtime (214.4s validation, 249.8s test) includes rolling per-origin fitting plus forecasting."
    )

    # 2. Grouped error metrics chart
    st.markdown('<div class="bsd-section-title">Error Metrics by Model</div>', unsafe_allow_html=True)
    metric_labels = ["MAE", "RMSE", "Peak-Hour MAE"]
    metric_cols = [mae_col, rmse_col, peak_col]
    model_colors = {
        "lightgbm": COLORS["teal"],
        "holt_winters": COLORS["blue"],
        "seasonal_naive": COLORS["muted"],
    }

    fig_bar = go.Figure()
    for _, row in comp_df.iterrows():
        m_key = str(row["model"])
        y_vals = [float(row[c]) for c in metric_cols]
        fig_bar.add_trace(
            go.Bar(
                name=MODEL_DISPLAY_NAMES.get(m_key, m_key),
                x=metric_labels,
                y=y_vals,
                marker_color=model_colors.get(m_key, COLORS["ink"]),
                text=[f"{v:.1f}" for v in y_vals],
                textposition="outside",
                textfont=dict(size=11, color=COLORS["ink"]),
                hovertemplate="<b>%{x}</b><br>" + MODEL_DISPLAY_NAMES.get(m_key, m_key) + ": %{y:.2f} rentals/hr<extra></extra>",
            )
        )

    max_err = max(float(comp_df[c].max()) for c in metric_cols)
    fig_bar.update_layout(
        barmode="group",
        height=330,
        margin=dict(l=12, r=12, t=34, b=10),
        paper_bgcolor=COLORS["surface"],
        plot_bgcolor=COLORS["surface"],
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color=COLORS["ink"]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0, font=dict(color=COLORS["ink"])),
        xaxis=dict(title=None, tickfont=dict(color=COLORS["ink"], size=12), linecolor=COLORS["border"]),
        yaxis=dict(
            title=dict(text="Error (rentals / hour)", font=dict(color=COLORS["ink"], size=12)),
            gridcolor="#E2E8F0",
            range=[0, max_err * 1.26],
            tickfont=dict(color=COLORS["muted"], size=11),
        ),
    )
    st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})

    # 3. Daily MAE trajectory across the 28 days of the split
    st.markdown('<div class="bsd-section-title">Daily MAE Across Split Dates</div>', unsafe_allow_html=True)
    fig_daily = go.Figure()
    dash_map = {"lightgbm": "solid", "holt_winters": "dot", "seasonal_naive": "dash"}
    for m_key in ["lightgbm", "holt_winters", "seasonal_naive"]:
        sub = daily_err_df.loc[daily_err_df["model"] == m_key]
        fig_daily.add_trace(
            go.Scatter(
                x=sub["origin_date"],
                y=sub["daily_mae"],
                mode="lines+markers",
                name=MODEL_DISPLAY_NAMES.get(m_key, m_key),
                line=dict(color=model_colors[m_key], width=2.2 if m_key == "lightgbm" else 1.7, dash=dash_map[m_key]),
                marker=dict(size=4.5),
                connectgaps=False,
                customdata=sub["evaluable_hours"],
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    + MODEL_DISPLAY_NAMES.get(m_key, m_key)
                    + "<br>Daily MAE: %{y:.1f} rentals/hr<br>Evaluable hours: %{customdata}/24<extra></extra>"
                ),
            )
        )

    fig_daily.update_layout(
        height=320,
        margin=dict(l=12, r=12, t=26, b=10),
        paper_bgcolor=COLORS["surface"],
        plot_bgcolor=COLORS["surface"],
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color=COLORS["ink"]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0, font=dict(color=COLORS["ink"])),
        xaxis=dict(
            title=None,
            type="date",
            tickformat="%b %d",
            nticks=5,
            showgrid=True,
            gridcolor="#F1F5F9",
            tickfont=dict(color=COLORS["muted"], size=11),
        ),
        yaxis=dict(
            title=dict(text="Daily MAE (rentals / hr)", font=dict(color=COLORS["ink"], size=12)),
            showgrid=True,
            gridcolor="#E2E8F0",
            rangemode="tozero",
            tickfont=dict(color=COLORS["muted"], size=11),
        ),
        hovermode="x unified",
    )
    st.plotly_chart(fig_daily, use_container_width=True, config={"displayModeBar": False})

    # 4. Selection rationale + tuning details
    st.markdown('<div class="bsd-section-title">Selection Rationale & Criteria</div>', unsafe_allow_html=True)
    rationale = html.escape(str(selection.get("selection_rationale", "")))
    criteria_items = selection.get("selection_criteria", {}).get("hierarchy", [])
    criteria_html = "".join(f'<li style="margin-bottom:4px;">{html.escape(str(c))}</li>' for c in criteria_items)
    rationale_html = (
        f'<div class="bsd-surface" style="margin-bottom:12px;">'
        f'<div class="bsd-kicker">Frozen Selection Decision</div>'
        f'<div style="font-size:13.5px;color:{COLORS["ink"]};line-height:1.6;margin:4px 0 10px 0;">{rationale}</div>'
        f'<div class="bsd-kicker">Selection Hierarchy</div>'
        f'<ul style="margin:4px 0 0 18px;padding:0;font-size:13px;color:{COLORS["ink"]};line-height:1.5;">{criteria_html}</ul>'
        f'</div>'
    )
    st.markdown(rationale_html, unsafe_allow_html=True)

    with st.expander("Validation-Only Hyperparameter Tuning Tables (LightGBM & Holt-Winters)"):
        st.caption("All hyperparameter tuning was performed strictly on the validation split before holdout test evaluation.")
        st.markdown("**LightGBM Tuning Configurations**")
        st.dataframe(lgb_tuning_df, use_container_width=True, hide_index=True)
        st.markdown("**Holt-Winters Tuning Configurations**")
        st.dataframe(hw_tuning_df, use_container_width=True, hide_index=True)
