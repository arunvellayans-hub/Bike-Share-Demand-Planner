"""Main Streamlit entrypoint for the Bike-Share Demand Planner."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure project root is importable when invoked via `streamlit run app/streamlit_app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components.navigation import render_sidebar
from app.data_loader import MODEL_DISPLAY_NAMES, load_app_metadata
from app.views.daily_planning import render_daily_planning_page
from app.views.model_performance import render_model_performance_page
from app.views.trust_methodology import render_trust_methodology_page
from app.theme import inject_global_styles


def main() -> None:
    st.set_page_config(
        page_title="Bike-Share Demand Planner",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_global_styles()

    meta = load_app_metadata()
    selected_label = MODEL_DISPLAY_NAMES.get(meta.selected_model, meta.selected_model)
    active_page = render_sidebar(selected_label)

    if active_page == "Daily Planning":
        render_daily_planning_page(meta)
    elif active_page == "Model Performance":
        render_model_performance_page()
    else:
        render_trust_methodology_page()


if __name__ == "__main__":
    main()
