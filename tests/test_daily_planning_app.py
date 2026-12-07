"""Unit and integration tests for the Daily Planning Streamlit data loader and helpers."""

from __future__ import annotations

import pandas as pd
import pytest

from app.components.peaks import _clean_peak_text
from app.components.summary import compute_actual_daily_summary
from app.data_loader import (
    build_hourly_view,
    get_split_for_date,
    load_app_metadata,
    load_explanation_day,
    load_forecast_day,
)


def test_app_metadata_covers_56_dates() -> None:
    meta = load_app_metadata()
    assert meta.selected_model == "lightgbm"
    assert len(meta.validation_dates) == 28
    assert len(meta.test_dates) == 28
    assert len(meta.available_dates) == 56
    assert get_split_for_date("2012-11-06", meta) == "validation"
    assert get_split_for_date("2012-12-12", meta) == "test"


def test_seasonal_naive_missing_hours_preserved_not_zero() -> None:
    forecast_df = load_forecast_day("seasonal_naive", "2012-11-06")
    assert len(forecast_df) == 24
    missing = forecast_df.loc[~forecast_df["prediction_available"]]
    assert len(missing) == 13
    assert missing["raw_prediction"].isna().all()
    assert missing["display_prediction"].isna().all()
    assert (missing["display_status"] == "Unavailable").all()


def test_holt_winters_clipped_hours_and_on_demand_fallback() -> None:
    # Precomputed demo date with 4 clipped overnight hours
    hw_demo_df = load_forecast_day("holt_winters", "2012-12-12")
    clipped = hw_demo_df.loc[hw_demo_df["was_clipped"]]
    assert len(clipped) == 4
    assert (clipped["raw_prediction"] < 0).all()
    assert (clipped["display_prediction"] == 0.0).all()
    assert (clipped["display_status"] == "Clipped to zero").all()

    precomputed_exp = load_explanation_day("holt_winters", "2012-12-12")
    assert precomputed_exp["_artifact_source"] == "precomputed"

    # Non-demo date computed on demand in memory without writing to artifacts/
    on_demand_exp = load_explanation_day("holt_winters", "2012-12-15")
    assert on_demand_exp["_artifact_source"] == "on_demand"
    assert len(on_demand_exp["predicted_values"]) == 24
    assert on_demand_exp["reconciliation"]["reconciled"] is True


def test_christmas_missing_actual_preserved_and_hourly_view() -> None:
    forecast_df = load_forecast_day("lightgbm", "2012-12-25")
    exp = load_explanation_day("lightgbm", "2012-12-25")
    hourly_df = build_hourly_view(forecast_df, exp)
    assert len(hourly_df) == 24
    missing_actuals = hourly_df.loc[~hourly_df["actual_available"]]
    assert len(missing_actuals) == 1
    assert pd.isna(missing_actuals["actual"].iloc[0])
    assert hourly_df["comparable_mean"].notna().all()

    obs_sum, act_count, missing_hrs = compute_actual_daily_summary(hourly_df)
    assert obs_sum is not None
    assert act_count == 23
    assert missing_hrs == ["03:00"]

    full_df = build_hourly_view(
        load_forecast_day("lightgbm", "2012-12-12"),
        load_explanation_day("lightgbm", "2012-12-12"),
    )
    full_sum, full_count, full_missing = compute_actual_daily_summary(full_df)
    assert full_sum is not None
    assert full_count == 24
    assert full_missing == []


def test_clean_peak_text_deduplicates_caution_prefix() -> None:
    warn = "Historical data is incomplete."
    raw = f"Peak #1 at 08:00: expected demand is 500 rentals. Caution (Less reliable): {warn}"
    cleaned = _clean_peak_text(raw, warn)
    assert "Caution" not in cleaned
    assert warn not in cleaned
    assert cleaned == "Peak #1 at 08:00: expected demand is 500 rentals."


def test_load_model_holdout_summary_matches_frozen_test_metrics() -> None:
    from app.data_loader import load_model_holdout_summary

    lgb = load_model_holdout_summary("lightgbm")
    hw = load_model_holdout_summary("holt_winters")
    sn = load_model_holdout_summary("seasonal_naive")

    assert lgb["mae"] == pytest.approx(40.734185, abs=1e-6)
    assert lgb["rmse"] == pytest.approx(65.290216, abs=1e-6)
    assert lgb["evaluable_count"] == 670
    assert lgb["available_prediction_count"] == 672

    assert hw["mae"] == pytest.approx(59.271425, abs=1e-6)
    assert hw["rmse"] == pytest.approx(102.18464, abs=1e-6)
    assert hw["evaluable_count"] == 670
    assert hw["available_prediction_count"] == 672

    assert sn["mae"] == pytest.approx(63.056886, abs=1e-6)
    assert sn["rmse"] == pytest.approx(110.348224, abs=1e-6)
    assert sn["evaluable_count"] == 668
    assert sn["available_prediction_count"] == 670
