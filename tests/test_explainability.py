"""Tests for the model-faithful offline explainability engine."""

from __future__ import annotations

from datetime import timedelta
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pytest

from src.explainability.comparable_days import compute_comparable_day_stats
from src.explainability.explanation_engine import ExplanationEngine, save_explanation_artifact
from src.explainability.model_adapters import (
    HoltWintersExplanationAdapter,
    LightGBMExplanationAdapter,
    SeasonalNaiveExplanationAdapter,
)
from src.explainability.templates import FORBIDDEN_OPERATOR_TOKENS, validate_operator_text
from src.features.feature_pipeline import build_supervised_dataset
from src.models.lightgbm_model import LightGBMForecaster
from src.models.seasonal_naive import SeasonalNaiveForecaster


def _make_synthetic_history(
    days: int = 35,
    start: str = "2024-01-01 00:00:00",
    drop_timestamps: tuple[str, ...] = (),
    holiday_dates: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Create synthetic hourly dataset with diurnal + weekly pattern."""
    ts = pd.date_range(start=start, periods=days * 24, freq="h")
    drop_set = {pd.Timestamp(t) for t in drop_timestamps}
    if drop_set:
        ts = pd.DatetimeIndex([t for t in ts if t not in drop_set])

    n = len(ts)
    hour = ts.hour.to_numpy(dtype=float)
    is_weekend = (ts.dayofweek >= 5).astype(int)
    hol_set = {pd.Timestamp(d).normalize() for d in holiday_dates}
    is_holiday = np.array([1 if t.normalize() in hol_set else 0 for t in ts], dtype=int)
    workingday = ((is_weekend == 0) & (is_holiday == 0)).astype(int)

    # Clear commute peak at 8, 17, 18
    cnt = (
        60.0
        + 25.0 * np.sin(2.0 * np.pi * hour / 24.0)
        + 120.0 * (hour == 8).astype(float)
        + 150.0 * (hour == 17).astype(float)
        + 130.0 * (hour == 18).astype(float)
        - 30.0 * is_weekend
    )
    return pd.DataFrame(
        {
            "instant": np.arange(1, n + 1),
            "dteday": ts.strftime("%Y-%m-%d"),
            "timestamp": ts,
            "season": np.ones(n, dtype=int),
            "yr": np.zeros(n, dtype=int),
            "mnth": ts.month,
            "hr": ts.hour,
            "holiday": is_holiday,
            "weekday": ts.weekday,
            "workingday": workingday,
            "weathersit": np.ones(n, dtype=int),
            "temp": np.full(n, 0.4),
            "atemp": np.full(n, 0.4),
            "hum": np.full(n, 0.5),
            "windspeed": np.full(n, 0.1),
            "casual": np.full(n, 8.0),
            "registered": cnt - 8.0,
            "cnt": cnt,
        }
    )


def _fit_synthetic_lgbm(df: pd.DataFrame, train_end_origin: str) -> LightGBMForecaster:
    origins = pd.date_range("2024-01-02", train_end_origin, freq="D")
    train_subset = df.loc[df["timestamp"] <= pd.Timestamp(train_end_origin) + timedelta(hours=23)].copy()
    feat_df = build_supervised_dataset(train_subset, origins, label_df=train_subset)
    return LightGBMForecaster(n_estimators=40, num_leaves=15, random_state=42).fit(feat_df)


def test_no_future_data_or_actuals_and_deterministic_repeatability() -> None:
    """1, 2, 14. Corrupting future/same-day cnt & weather cannot alter explanation outputs."""
    df = _make_synthetic_history(days=36)
    origin = pd.Timestamp("2024-02-01 00:00:00")
    model = _fit_synthetic_lgbm(df, "2024-01-31")
    adapter = LightGBMExplanationAdapter(model)

    engine_1 = ExplanationEngine(df)
    exp_1 = engine_1.explain_forecast_day("lightgbm", adapter, origin)
    exp_2 = engine_1.explain_forecast_day("lightgbm", adapter, origin)
    assert exp_1 == exp_2

    # Deliberately corrupt actual demand & weather on and after origin (including reversing peaks!)
    df_future_corrupted = df.copy()
    mask_ge = df_future_corrupted["timestamp"] >= origin
    df_future_corrupted.loc[mask_ge, "cnt"] = 999999.0
    # Make actual hour 3 huge on origin day to ensure top-3 peaks ignore actuals
    df_future_corrupted.loc[
        df_future_corrupted["timestamp"] == pd.Timestamp("2024-02-01 03:00:00"), "cnt"
    ] = 5000000.0
    df_future_corrupted.loc[mask_ge, "temp"] = 99.0

    engine_corrupted = ExplanationEngine(df_future_corrupted)
    exp_corrupted = engine_corrupted.explain_forecast_day("lightgbm", adapter, origin)
    assert exp_1 == exp_corrupted


def test_lightgbm_contribution_reconciliation_and_no_technical_names() -> None:
    """3, 8, 9, 10, 11. Verify TreeSHAP reconciliation, peak selection, binding, and clean text."""
    df = _make_synthetic_history(days=36)
    origin = pd.Timestamp("2024-02-01 00:00:00")
    model = _fit_synthetic_lgbm(df, "2024-01-31")
    adapter = LightGBMExplanationAdapter(model)

    exp = ExplanationEngine(df).explain_forecast_day("lightgbm", adapter, origin)

    assert exp["reconciliation"]["reconciled"] is True
    assert exp["reconciliation"]["max_abs_difference"] < 1e-4

    # Top 3 predicted peaks must match the 3 highest predicted_values hours (17, 18, 8)
    pred_df = pd.DataFrame(exp["predicted_values"])
    expected_top3_hours = (
        pred_df.sort_values(["prediction", "hour"], ascending=[False, True])
        .head(3)["hour"]
        .tolist()
    )
    actual_peak_hours = [p["hour"] for p in exp["top_three_peaks"]]
    assert actual_peak_hours == expected_top3_hours

    # Verify numerical binding: daily total & reference total appear in summary text
    daily = exp["daily_explanation"]
    summary_text = daily["operator_summary"]
    assert f"{daily['predicted_daily_total']:,.0f}" in summary_text
    assert f"{daily['comparable_reference_total']:,.0f}" in summary_text

    # No forbidden technical feature names anywhere in operator-facing text
    validate_operator_text(summary_text)
    validate_operator_text(daily["operator_recommendation"])
    for peak in exp["top_three_peaks"]:
        validate_operator_text(peak["operator_explanation"])
        for tok in FORBIDDEN_OPERATOR_TOKENS:
            assert not re.search(rf"\b{re.escape(tok)}\b", peak["operator_explanation"], re.IGNORECASE)


def test_seasonal_naive_reference_and_missing_history_handling() -> None:
    """4 & 5. Verify Seasonal Naive explains t-168h reference and missing observations."""
    # Drop 2024-01-25 17:00 (168h before 2024-02-01 17:00)
    missing_ts = "2024-01-25 17:00:00"
    df = _make_synthetic_history(days=36, drop_timestamps=(missing_ts,))
    origin = pd.Timestamp("2024-02-01 00:00:00")

    adapter = SeasonalNaiveExplanationAdapter(SeasonalNaiveForecaster(season_length_hours=168))
    exp = ExplanationEngine(df).explain_forecast_day("seasonal_naive", adapter, origin)

    # Hour 17 must be unavailable in predicted_values and reliability must flag it
    hr17 = [p for p in exp["predicted_values"] if p["hour"] == 17][0]
    assert hr17["prediction_available"] is False
    assert hr17["prediction"] is None
    assert exp["reliability"]["status"] == "Less reliable"
    assert "unavailable_predictions" in exp["reliability"]["flags"]
    assert "1 hour(s)" in exp["daily_explanation"]["operator_summary"]
    assert "7 days earlier" in exp["daily_explanation"]["operator_summary"]
    assert "2024-01-25" in exp["daily_explanation"]["operator_summary"]
    validate_operator_text(exp["daily_explanation"]["operator_summary"])


def test_holt_winters_component_isolation_matches_configured_components() -> None:
    """6. Verify HW explains level/seasonal/trend only when those components exist."""
    df = _make_synthetic_history(days=20)
    origin = pd.Timestamp("2024-01-20 00:00:00")

    # Model without trend: explanation must NOT claim trend or damping
    hw_no_trend = HoltWintersExplanationAdapter(
        trend=False,
        damped_trend=False,
        seasonal_periods=168,
        learned_params=[0.2, 0.05],
        config_label="Config C",
    )
    exp_no_trend = ExplanationEngine(df).explain_forecast_day("holt_winters", hw_no_trend, origin)
    assert exp_no_trend["reconciliation"]["reconciled"] is True
    assert "trend" not in exp_no_trend["daily_explanation"]["operator_summary"].lower()
    assert "damped" not in exp_no_trend["daily_explanation"]["operator_summary"].lower()

    # Model with damped trend: explanation includes damped trend and reconciles exactly
    hw_damped = HoltWintersExplanationAdapter(
        trend=True,
        damped_trend=True,
        seasonal_periods=168,
        learned_params=[0.2, 0.001, 0.05, 0.9],
        config_label="Config B",
    )
    exp_damped = ExplanationEngine(df).explain_forecast_day("holt_winters", hw_damped, origin)
    assert exp_damped["reconciliation"]["reconciled"] is True
    assert "damped trend" in exp_damped["daily_explanation"]["operator_summary"].lower()
    validate_operator_text(exp_damped["daily_explanation"]["operator_summary"])


def test_comparable_day_minimum_sample_and_fallback_tiers() -> None:
    """7. Verify comparable-day exact match, fallback tier, and empty-history fallback."""
    # Only 6 days prior history (2024-01-01..2024-01-06) -> 1 weekend day, 5 weekdays
    df = _make_synthetic_history(days=8, holiday_dates=("2024-01-07",))

    # For holiday 2024-01-07 (Sunday, holiday=1), no prior holidays exist -> fallback tier
    stats_fallback = compute_comparable_day_stats(
        history_df=df,
        forecast_origin="2024-01-07 00:00:00",
        target_calendar_profile={"is_holiday": 1, "is_weekend": 1, "season": 1},
        min_comparable_days=4,
    )
    assert stats_fallback.fallback_used is True
    assert stats_fallback.matching_tier == "same_weekend_status"
    assert stats_fallback.comparable_day_count == 1
    assert stats_fallback.insufficient_history is True

    # Day 1 (2024-01-01) has zero prior history -> no_comparable_days
    stats_empty = compute_comparable_day_stats(
        history_df=df,
        forecast_origin="2024-01-01 00:00:00",
        target_calendar_profile={"is_holiday": 0, "is_weekend": 0, "season": 1},
    )
    assert stats_empty.comparable_day_count == 0
    assert stats_empty.reference_daily_total is None
    assert stats_empty.matching_tier == "no_comparable_days"


def test_reliability_warnings_normal_vs_unusual_and_model_switching(tmp_path: Path) -> None:
    """12 & 13. Verify Normal vs Less reliable flags, model-specific output, and artifact save."""
    # Normal history + mark 2024-02-02 as a holiday
    df = _make_synthetic_history(days=38, holiday_dates=("2024-02-02",))
    lgb_model = _fit_synthetic_lgbm(df, "2024-01-31")
    lgb_adapter = LightGBMExplanationAdapter(lgb_model)
    sn_adapter = SeasonalNaiveExplanationAdapter(SeasonalNaiveForecaster())
    hw_adapter = HoltWintersExplanationAdapter(
        trend=True,
        damped_trend=False,
        seasonal_periods=168,
        learned_params=[0.2, 0.001, 0.05],
        config_label="Config A",
    )

    engine = ExplanationEngine(df)

    # Normal weekday (2024-02-01, Thursday, non-holiday, full history)
    exp_normal = engine.explain_forecast_day("lightgbm", lgb_adapter, "2024-02-01 00:00:00")
    assert exp_normal["reliability"]["status"] == "Normal reliability"

    # Unusual holiday (2024-02-02)
    exp_holiday = engine.explain_forecast_day("lightgbm", lgb_adapter, "2024-02-02 00:00:00")
    assert exp_holiday["reliability"]["status"] == "Less reliable"
    assert "holiday" in exp_holiday["reliability"]["flags"]

    # Switching selected model on same origin changes explanation content faithfully
    exp_sn = engine.explain_forecast_day("seasonal_naive", sn_adapter, "2024-02-01 00:00:00")
    exp_hw = engine.explain_forecast_day("holt_winters", hw_adapter, "2024-02-01 00:00:00")

    assert exp_normal["model_identifier"] == "lightgbm"
    assert exp_sn["model_identifier"] == "seasonal_naive"
    assert exp_hw["model_identifier"] == "holt_winters"
    assert exp_normal["daily_explanation"]["operator_summary"] != exp_sn["daily_explanation"]["operator_summary"]
    assert exp_sn["daily_explanation"]["operator_summary"] != exp_hw["daily_explanation"]["operator_summary"]

    saved_path = save_explanation_artifact(exp_normal, output_dir=tmp_path)
    assert saved_path == tmp_path / "lightgbm" / "2024-02-01.json"
    loaded = json.loads(saved_path.read_text(encoding="utf-8"))
    assert loaded["forecast_date"] == "2024-02-01"
