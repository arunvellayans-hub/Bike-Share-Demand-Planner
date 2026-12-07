"""Synthetic-data unit tests for state-space Holt-Winters forecasting."""

from __future__ import annotations

from datetime import timedelta
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models.holt_winters import (
    HoltWintersForecaster,
    evaluate_holt_winters_rolling_origin,
    tune_holt_winters_on_validation,
)


def _make_synthetic_weekly_hourly(
    days: int = 24,
    start: str = "2024-01-01 00:00:00",
    drop_timestamps: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Create deterministic hourly series with strong 24h + 168h seasonality."""
    ts = pd.date_range(start=start, periods=days * 24, freq="h")
    drop_set = {pd.Timestamp(t) for t in drop_timestamps}
    if drop_set:
        ts = pd.DatetimeIndex([t for t in ts if t not in drop_set])

    hour = ts.hour.to_numpy(dtype=float)
    dow = ts.dayofweek.to_numpy(dtype=float)
    # Strictly positive demand with daily and weekly periodicity
    cnt = (
        200.0
        + 80.0 * np.sin(2.0 * np.pi * hour / 24.0)
        + 30.0 * np.cos(2.0 * np.pi * dow / 7.0)
    )
    return pd.DataFrame({"timestamp": ts, "cnt": cnt})


def test_24h_horizon_forecast_origin_and_seasonal_period_168() -> None:
    """1, 2, 6. Verify 24h horizon, midnight origin, and weekly seasonal period 168."""
    df = _make_synthetic_weekly_hourly(days=18)
    origin = pd.Timestamp("2024-01-19 00:00:00")

    model = HoltWintersForecaster(
        trend=True,
        damped_trend=True,
        seasonal="add",
        seasonal_periods=168,
        maxiter=3,
        config_label="Config B",
    ).fit(df, cutoff_origin=origin, fixed_params=[0.2, 0.001, 0.05, 0.9])

    assert model.fit_succeeded_ is True
    info = model.get_model_info()
    assert info["seasonal_periods"] == 168
    assert info["seasonal"] == "add"
    assert info["damped_trend"] is True

    preds = model.predict(origin)
    assert len(preds) == 24
    assert "actual" not in preds.columns
    assert (preds["forecast_origin"] == origin).all()
    assert preds["target_timestamp"].iloc[0] == origin
    assert preds["target_timestamp"].iloc[-1] == origin + timedelta(hours=23)
    assert preds["prediction_available"].all()


def test_no_future_observations_used_during_fitting() -> None:
    """3. Verify observations >= forecast_origin are excluded and cannot alter predictions."""
    df = _make_synthetic_weekly_hourly(days=20)
    origin = pd.Timestamp("2024-01-17 00:00:00")

    m_clean = HoltWintersForecaster(maxiter=2).fit(
        df, cutoff_origin=origin, fixed_params=[0.2, 0.001, 0.05]
    )
    preds_clean = m_clean.predict(origin)

    df_corrupted = df.copy()
    df_corrupted.loc[df_corrupted["timestamp"] >= origin, "cnt"] = 999999.0
    m_corrupted = HoltWintersForecaster(maxiter=2).fit(
        df_corrupted, cutoff_origin=origin, fixed_params=[0.2, 0.001, 0.05]
    )
    preds_corrupted = m_corrupted.predict(origin)

    pd.testing.assert_frame_equal(preds_clean, preds_corrupted)


def test_missing_timestamps_preserved_as_nan_and_handled_without_zero_fill() -> None:
    """4 & 5. Verify missing timestamps remain NaN (never 0) and Kalman filter succeeds."""
    missing = ("2024-01-03 08:00:00", "2024-01-10 14:00:00", "2024-01-10 15:00:00")
    df = _make_synthetic_weekly_hourly(days=18, drop_timestamps=missing)
    origin = pd.Timestamp("2024-01-19 00:00:00")

    model = HoltWintersForecaster(trend=False, seasonal_periods=168, maxiter=2)
    reg_series = model._prepare_regular_hourly_series(df, cutoff_origin=origin)
    for ts_str in missing:
        assert np.isnan(reg_series.loc[pd.Timestamp(ts_str)])
    assert (reg_series == 0.0).sum() == 0

    model.fit(df, cutoff_origin=origin, fixed_params=[0.2, 0.05])
    assert model.fit_succeeded_ is True
    assert model.history_missing_count_ == len(missing)

    preds = model.predict(origin)
    assert preds["prediction_available"].all()


def test_minimum_history_enforcement_and_failure_handling() -> None:
    """7 & 12. Verify insufficient history fails gracefully and records failure reason."""
    # Only 10 days = 240h (< 336h minimum)
    short_df = _make_synthetic_weekly_hourly(days=10)
    origin = pd.Timestamp("2024-01-11 00:00:00")

    model = HoltWintersForecaster(min_history_hours=336).fit(
        short_df, cutoff_origin=origin
    )
    assert model.fit_succeeded_ is False
    assert "Insufficient history" in (model.failure_reason_ or "")

    preds = model.predict(origin)
    assert len(preds) == 24
    assert (~preds["prediction_available"]).all()
    assert preds["prediction"].isna().all()

    # Also check sparse non-missing count below min_non_missing_observations
    df_sparse = _make_synthetic_weekly_hourly(days=15)
    df_sparse = df_sparse.iloc[::4].copy()  # only 90 observations across 360h grid
    sparse_model = HoltWintersForecaster(
        min_history_hours=336, min_non_missing_observations=168
    ).fit(df_sparse, cutoff_origin=pd.Timestamp("2024-01-16 00:00:00"))
    assert sparse_model.fit_succeeded_ is False
    assert "Insufficient non-missing observations" in (sparse_model.failure_reason_ or "")

    # Rolling evaluation must record fit failures instead of crashing
    eval_df = _make_synthetic_weekly_hourly(days=12).iloc[10 * 24 :].copy()
    fc, metrics = evaluate_holt_winters_rolling_origin(
        history_pool_df=short_df,
        evaluation_df=eval_df,
        min_history_hours=336,
        learned_params=[0.2, 0.001, 0.05],
    )
    assert metrics["fit_failure_count"] == 2
    assert len(metrics["fit_failures"]) == 2
    assert metrics["available_prediction_count"] == 0
    assert len(fc) == 48


def test_reproducibility_and_save_load_consistency(tmp_path: Path) -> None:
    """8. Verify repeated runs and joblib save/load produce identical forecasts."""
    df = _make_synthetic_weekly_hourly(days=16)
    origin = pd.Timestamp("2024-01-17 00:00:00")

    m1 = HoltWintersForecaster(trend=False, maxiter=3).fit(df, cutoff_origin=origin)
    m2 = HoltWintersForecaster(trend=False, maxiter=3).fit(df, cutoff_origin=origin)

    assert m1.fit_succeeded_ and m2.fit_succeeded_
    p1 = m1.predict(origin)
    p2 = m2.predict(origin)
    pd.testing.assert_frame_equal(p1, p2)

    m_path = tmp_path / "hw.joblib"
    c_path = tmp_path / "hw_cfg.json"
    m1.save(m_path, c_path)
    assert m_path.exists() and c_path.exists()

    loaded = HoltWintersForecaster.load(m_path)
    p_loaded = loaded.predict(origin)
    pd.testing.assert_frame_equal(p1, p_loaded)


def test_validation_tuning_test_isolation_and_missing_actuals_preserved() -> None:
    """9, 10, 11. Verify validation-only config selection, test isolation, and NaN actuals."""
    # 18 days train + 2 days validation (drop 1 actual hour in validation)
    missing_val_ts = "2024-01-19 05:00:00"
    full = _make_synthetic_weekly_hourly(days=20, drop_timestamps=(missing_val_ts,))
    split_ts = pd.Timestamp("2024-01-19 00:00:00")
    train_df = full.loc[full["timestamp"] < split_ts].copy()
    val_df = full.loc[full["timestamp"] >= split_ts].copy()

    configs = [
        {"name": "Config A", "trend": True, "damped_trend": False, "seasonal": "add", "seasonal_periods": 168},
        {"name": "Config B", "trend": True, "damped_trend": True, "seasonal": "add", "seasonal_periods": 168},
        {"name": "Config C", "trend": False, "damped_trend": False, "seasonal": "add", "seasonal_periods": 168},
    ]

    tuning_df, selected_cfg, _, val_forecasts, val_metrics = (
        tune_holt_winters_on_validation(
            train_df=train_df,
            val_df=val_df,
            tuning_configs=configs,
            maxiter=2,
        )
    )

    assert len(tuning_df) == 3
    assert tuning_df["selected"].sum() == 1
    sel_row = tuning_df.loc[tuning_df["selected"]].iloc[0]
    assert sel_row["mae"] == tuning_df["mae"].min()
    assert selected_cfg["name"] == sel_row["config_name"]

    # Missing actual observation in validation must be preserved as NaN (47/48 evaluable)
    assert val_metrics["total_forecast_count"] == 48
    assert val_metrics["available_actual_count"] == 47
    assert val_metrics["missing_actual_count"] == 1
    missing_row = val_forecasts.loc[
        val_forecasts["target_timestamp"] == pd.Timestamp(missing_val_ts)
    ].iloc[0]
    assert np.isnan(missing_row["actual"])

    # Verify tuning signature does not accept test data
    sig_params = inspect.signature(tune_holt_winters_on_validation).parameters
    assert "test_df" not in sig_params
