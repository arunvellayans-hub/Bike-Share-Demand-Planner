"""Daily Planning page header and inline date/model controls."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from app.data_loader import AppMetadata, MODEL_DISPLAY_NAMES, MODEL_ORDER, get_split_for_date
from app.theme import COLORS, reliability_badge_colors, render_pill


def _calendar_label(profile: dict[str, Any], date_str: str) -> str:
    day_name = pd.Timestamp(date_str).strftime("%a")
    if int(profile.get("is_holiday", 0)) == 1:
        return f"{day_name} - Holiday"
    if int(profile.get("is_weekend", 0)) == 1:
        return f"{day_name} - Weekend"
    return f"{day_name} - Working day"


def render_daily_header(
    meta: AppMetadata,
) -> tuple[str, str]:
    """Render page title and compact inline controls; return (selected_date, selected_model)."""
    st.markdown(
        f"""
        <div style="margin-bottom: 10px;">
            <h1 style="font-size:24px;font-weight:700;color:{COLORS["ink"]};margin:0;letter-spacing:-0.02em;">
                Daily Demand Plan
            </h1>
            <div style="font-size:13px;color:{COLORS["muted"]};margin-top:2px;">
                Historical 24-hour simulation (2012-11-06 to 2012-12-31) with peak windows and model-faithful explanations.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_date, col_model = st.columns([1.3, 1.0], gap="medium")

    with col_date:
        default_idx = meta.available_dates.index(meta.default_date)
        selected_date = st.selectbox(
            "Forecast Date (00:00 Origin)",
            options=meta.available_dates,
            index=default_idx,
            format_func=lambda d: f"{d}  ({get_split_for_date(d, meta).capitalize()})",
        )

    with col_model:
        selected_model = st.selectbox(
            "Forecasting Model",
            options=MODEL_ORDER,
            index=0,
            format_func=lambda m: MODEL_DISPLAY_NAMES.get(m, m),
        )

    return str(selected_date), str(selected_model)


def render_context_strip(
    date_str: str,
    model_name: str,
    meta: AppMetadata,
    explanation: dict[str, Any],
) -> None:
    """Render compact metadata strip below controls."""
    split_label = "Holdout Test" if get_split_for_date(date_str, meta) == "test" else "Validation"
    cal_profile = explanation.get("calendar_profile", {})
    cal_text = _calendar_label(cal_profile, date_str)
    rel_status = str(explanation.get("reliability", {}).get("status", "Unknown"))
    rel_fg, rel_bg = reliability_badge_colors(rel_status)
    rel_pill = render_pill(rel_status, rel_fg, rel_bg)
    model_ver = str(explanation.get("model_version", ""))
    src = str(explanation.get("_artifact_source", "precomputed"))
    src_note = "Precomputed explanation" if src == "precomputed" else "On-demand explanation (in-memory)"

    st.markdown(
        f"""
        <div style="display:flex;flex-wrap:wrap;align-items:center;gap:14px;
                    padding:8px 12px;margin:4px 0 10px 0;
                    background:{COLORS["surface"]};border:1px solid {COLORS["border"]};border-radius:6px;
                    font-size:12px;color:{COLORS["muted"]};">
            <span><strong style="color:{COLORS["ink"]};">Split:</strong> {split_label}</span>
            <span><strong style="color:{COLORS["ink"]};">Calendar:</strong> {cal_text}</span>
            <span><strong style="color:{COLORS["ink"]};">Model:</strong> {MODEL_DISPLAY_NAMES.get(model_name, model_name)} ({model_ver})</span>
            <span><strong style="color:{COLORS["ink"]};">Reliability:</strong> {rel_pill}</span>
            <span style="margin-left:auto;">{src_note}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_holdout_performance_strip(
    model_name: str,
    holdout_metrics: dict[str, Any],
) -> None:
    """Render compact aggregate holdout performance summary for the selected model."""
    display_name = MODEL_DISPLAY_NAMES.get(model_name, model_name)
    mae = holdout_metrics.get("mae")
    rmse = holdout_metrics.get("rmse")
    evaluable_hrs = int(holdout_metrics.get("evaluable_count", 0) or 0)
    avail_pred_hrs = int(holdout_metrics.get("available_prediction_count", 0) or 0)
    total_hrs = int(holdout_metrics.get("total_forecast_count", 672) or 672)
    eval_cov = float(holdout_metrics.get("evaluation_coverage", 0.0) or 0.0) * 100.0

    mae_str = f"{float(mae):.2f}" if mae is not None else "Unavailable"
    rmse_str = f"{float(rmse):.2f}" if rmse is not None else "Unavailable"

    st.markdown(
        f"""
        <div style="padding:8px 12px;margin:0 0 14px 0;
                    background:{COLORS["surface_subtle"]};border:1px solid {COLORS["border"]};border-radius:6px;
                    font-size:12px;color:{COLORS["muted_dark"]};">
            <div style="display:flex;flex-wrap:wrap;align-items:center;gap:10px 18px;">
                <span style="font-weight:600;text-transform:uppercase;letter-spacing:0.04em;color:{COLORS["muted"]};">Aggregate Holdout Performance (Test Split: 2012-12-04 to 2012-12-31)</span>
                <span><strong style="color:{COLORS["ink"]};">Model:</strong> {display_name}</span>
                <span><strong style="color:{COLORS["ink"]};">Holdout MAE:</strong> <span class="bsd-tabular">{mae_str}</span></span>
                <span><strong style="color:{COLORS["ink"]};">Holdout RMSE:</strong> <span class="bsd-tabular">{rmse_str}</span></span>
                <span><strong style="color:{COLORS["ink"]};">Evaluated Actual Hrs:</strong> <span class="bsd-tabular">{evaluable_hrs} / {total_hrs}</span></span>
                <span><strong style="color:{COLORS["ink"]};">Forecast Hrs Available:</strong> <span class="bsd-tabular">{avail_pred_hrs} / {total_hrs}</span></span>
                <span><strong style="color:{COLORS["ink"]};">Evaluation Coverage:</strong> <span class="bsd-tabular">{eval_cov:.1f}%</span></span>
            </div>
            <div style="font-size:11.5px;color:{COLORS["muted"]};margin-top:4px;">
                Aggregate 28-day holdout accuracy (not individual-day error); evaluated strictly on raw model predictions (hourly chart/table values apply zero-flooring for display).
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
