"""Daily Planning page composition."""

from __future__ import annotations

import streamlit as st

from app.components.charts import render_hourly_demand_chart
from app.components.explanations import render_explanation_section
from app.components.header import render_context_strip, render_daily_header
from app.components.peaks import render_peaks_section
from app.components.reliability import render_reliability_and_recommendation
from app.components.summary import render_summary_strip
from app.data_loader import (
    AppMetadata,
    build_hourly_view,
    load_explanation_day,
    load_forecast_day,
)


def render_daily_planning_page(meta: AppMetadata) -> None:
    """Render the complete Daily Planning operational view."""
    selected_date, selected_model = render_daily_header(meta)

    with st.spinner("Loading forecast and explanation artifacts..."):
        forecast_df = load_forecast_day(selected_model, selected_date)
        explanation = load_explanation_day(selected_model, selected_date)
        hourly_df = build_hourly_view(forecast_df, explanation)

    render_context_strip(selected_date, selected_model, meta, explanation)
    render_summary_strip(hourly_df, explanation)
    render_hourly_demand_chart(hourly_df, explanation)
    render_peaks_section(explanation)
    render_explanation_section(hourly_df, explanation)
    render_reliability_and_recommendation(explanation)
