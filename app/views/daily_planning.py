"""Daily Planning page composition."""

from __future__ import annotations

import streamlit as st

from app.components.charts import render_hourly_demand_chart
from app.components.explanations import render_explanation_section
from app.components.header import (
    render_context_strip,
    render_daily_header,
    render_holdout_performance_strip,
)
from app.components.peaks import render_peaks_section
from app.components.reliability import render_reliability_and_recommendation
from app.components.summary import render_summary_strip
from app.data_loader import (
    AppMetadata,
    build_hourly_view,
    load_explanation_day,
    load_forecast_day,
    load_model_holdout_summary,
)


def render_daily_planning_page(meta: AppMetadata) -> None:
    """Render the complete Daily Planning operational view."""
    selected_date, selected_model = render_daily_header(meta)

    spinner_msg = (
        "Loading forecast and Holt-Winters explanation (first uncached run ~10s, cached thereafter)..."
        if selected_model == "holt_winters"
        else "Loading forecast and explanation artifacts..."
    )
    with st.spinner(spinner_msg):
        forecast_df = load_forecast_day(selected_model, selected_date)
        explanation = load_explanation_day(selected_model, selected_date)
        hourly_df = build_hourly_view(forecast_df, explanation)
        holdout_metrics = load_model_holdout_summary(selected_model)

    render_context_strip(selected_date, selected_model, meta, explanation)
    render_holdout_performance_strip(selected_model, holdout_metrics)
    render_summary_strip(hourly_df, explanation)
    render_hourly_demand_chart(hourly_df, explanation)
    render_peaks_section(explanation)
    render_explanation_section(hourly_df, explanation)
    render_reliability_and_recommendation(explanation)
