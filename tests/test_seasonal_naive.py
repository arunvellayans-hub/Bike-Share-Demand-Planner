"""Unit tests for the Seasonal Naive baseline and evaluation metrics."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import compute_forecast_metrics
from src.models.seasonal_naive import (
    SeasonalNaiveForecaster,
    attach_actuals,
    evaluate_rolling_origin,
)


def _make_synthetic_series(
    start: str = "2024-01-01 00:00:00",
    days: int = 16,
    drop_timestamps: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Create deterministic hourly demand data with optional missing timestamps."""
    ts = pd.date_range(start=start, periods=days * 24, freq="h")
    drop_set = {pd.Timestamp(t) for t in drop_timestamps}
    if drop_set:
        ts = pd.DatetimeIndex([t for t in ts if t not in drop_set])

    n = len(ts)
    day_idx = (ts.normalize() - pd.Timestamp(start).normalize()).days
    cnt = 50.0 + 10.0 * day_idx + ts.hour.astype(float)
    return pd.DataFrame(
        {
            "timestamp": ts,
            "cnt": cnt,
            "casual": np.full(n, 5.0),
            "registered": cnt - 5.0,
        }
    )


def test_168_hour_lookup_24h_horizon_and_source_timestamps() -> None:
    """1, 2, 3. Verify 168-hour lookup, 24-hour horizon, and source timestamps."""
    df = _make_synthetic_series(days=12)
    origin = pd.Timestamp("2024-01-10 00:00:00")

    model = SeasonalNaiveForecaster(season_length_hours=168, horizon_hours=24).fit(df)
    preds = model.predict(origin)

    assert len(preds) == 24
    assert "actual" not in preds.columns
    assert (preds["forecast_origin"] == origin).all()
    assert preds["target_timestamp"].iloc[0] == pd.Timestamp("2024-01-10 00:00:00")
    assert preds["target_timestamp"].iloc[-1] == pd.Timestamp("2024-01-10 23:00:00")
    assert (
        preds["prediction_source_timestamp"]
        == preds["target_timestamp"] - timedelta(hours=168)
    ).all()
    assert preds["prediction_available"].all()

    # Check exact values from 2024-01-03 (day_idx=2 -> 50 + 20 + hour)
    expected = [70.0 + h for h in range(24)]
    assert preds["prediction"].tolist() == expected

    info = model.get_model_info()
    assert info["model_name"] == "seasonal_naive"
    assert info["season_length_hours"] == 168
    assert info["is_fitted"] is True


def test_missing_historical_observation_produces_unavailable_prediction() -> None:
    """4. Verify missing t-168h produces NaN prediction and prediction_available=False."""
    missing_source = "2024-01-03 08:00:00"
    df = _make_synthetic_series(days=12, drop_timestamps=(missing_source,))
    origin = pd.Timestamp("2024-01-10 00:00:00")

    model = SeasonalNaiveForecaster().fit(df)
    preds = model.predict(origin)

    row_08 = preds.loc[preds["target_timestamp"] == pd.Timestamp("2024-01-10 08:00:00")].iloc[0]
    assert row_08["prediction_source_timestamp"] == pd.Timestamp(missing_source)
    assert np.isnan(row_08["prediction"])
    assert bool(row_08["prediction_available"]) is False
    assert preds["prediction_available"].sum() == 23


def test_future_target_values_do_not_influence_predictions() -> None:
    """5. Verify altering forecast-day and future cnt leaves predictions unchanged."""
    df = _make_synthetic_series(days=14)
    origin = pd.Timestamp("2024-01-10 00:00:00")

    preds_clean = SeasonalNaiveForecaster().fit(df).predict(origin)

    df_corrupted = df.copy()
    df_corrupted.loc[df_corrupted["timestamp"] >= origin, "cnt"] = 999999.0
    preds_corrupted = SeasonalNaiveForecaster().fit(df_corrupted).predict(origin)

    pd.testing.assert_frame_equal(preds_clean, preds_corrupted)

    # Also verify season_length < horizon cannot leak from forecast horizon
    short_season_model = SeasonalNaiveForecaster(season_length_hours=6, horizon_hours=24).fit(df)
    short_preds = short_season_model.predict(origin)
    # Hours 0..5 have source < origin (valid), hours 6..23 have source >= origin (forbidden -> NaN)
    assert short_preds["prediction_available"].iloc[:6].all()
    assert (~short_preds["prediction_available"].iloc[6:]).all()


def test_actuals_attached_after_prediction_and_rolling_covers_all_days() -> None:
    """6 & 7. Verify actuals are attached post-prediction and rolling covers every day."""
    df = _make_synthetic_series(days=12)
    eval_df = df.loc[df["timestamp"] >= pd.Timestamp("2024-01-09 00:00:00")].copy()

    model = SeasonalNaiveForecaster().fit(df)
    raw_preds = model.predict("2024-01-09 00:00:00")
    assert "actual" not in raw_preds.columns

    attached = attach_actuals(raw_preds, eval_df)
    assert list(attached.columns) == [
        "forecast_origin",
        "target_timestamp",
        "actual",
        "prediction",
        "model_name",
        "prediction_source_timestamp",
        "prediction_available",
    ]

    forecasts, metrics = evaluate_rolling_origin(
        history_pool_df=df,
        evaluation_df=eval_df,
    )
    # Days 09, 10, 11, 12 -> 4 days * 24 hours = 96 rows
    assert len(forecasts) == 96
    assert forecasts["forecast_origin"].dt.normalize().nunique() == 4
    assert metrics["total_forecast_count"] == 96
    assert metrics["available_prediction_count"] == 96
    assert metrics["available_actual_count"] == 96


def test_coverage_and_peak_hour_mae_calculation() -> None:
    """8 & 9. Verify prediction coverage, evaluation coverage, and peak-hour MAE."""
    # Day 1: 4 hours -> top 3 actuals are 100, 80, 60 (predictions 90, 75, 50 -> errors 10, 5, 10)
    # Day 2: 4 hours -> top 3 actuals are 200, 150, 120; make hour with 200 missing prediction,
    # and make hour 0 missing actual!
    day1 = pd.Timestamp("2024-01-10 00:00:00")
    day2 = pd.Timestamp("2024-01-11 00:00:00")
    df = pd.DataFrame(
        {
            "forecast_origin": [day1] * 4 + [day2] * 4,
            "target_timestamp": [
                day1,
                day1 + timedelta(hours=1),
                day1 + timedelta(hours=2),
                day1 + timedelta(hours=3),
                day2,
                day2 + timedelta(hours=1),
                day2 + timedelta(hours=2),
                day2 + timedelta(hours=3),
            ],
            "actual": [20.0, 100.0, 80.0, 60.0, np.nan, 200.0, 150.0, 120.0],
            "prediction": [18.0, 90.0, 75.0, 50.0, 10.0, np.nan, 140.0, 100.0],
            "prediction_available": [True, True, True, True, True, False, True, True],
        }
    )

    metrics = compute_forecast_metrics(df, runtime_seconds=0.123, top_k_peak_hours=3)

    assert metrics["total_forecast_count"] == 8
    assert metrics["available_prediction_count"] == 7
    assert metrics["available_actual_count"] == 7
    assert metrics["evaluable_count"] == 6
    assert metrics["prediction_coverage"] == pytest.approx(7 / 8)
    assert metrics["evaluation_coverage"] == pytest.approx(6 / 8)

    # Overall evaluable errors: |20-18|=2, |100-90|=10, |80-75|=5, |60-50|=10, |150-140|=10, |120-100|=20
    expected_mae = (2 + 10 + 5 + 10 + 10 + 20) / 6
    expected_rmse = np.sqrt((2**2 + 10**2 + 5**2 + 10**2 + 10**2 + 20**2) / 6)
    assert metrics["mae"] == pytest.approx(expected_mae)
    assert metrics["rmse"] == pytest.approx(expected_rmse)

    # Peak hours per day (top 3 actuals):
    # Day 1 -> 100, 80, 60 (errors 10, 5, 10)
    # Day 2 -> 200 (pred NaN, not evaluable), 150 (err 10), 120 (err 20)
    # Total peak hours identified = 6, evaluable peak hours = 5
    assert metrics["peak_hour_total_count"] == 6
    assert metrics["peak_hour_evaluable_count"] == 5
    assert metrics["peak_hour_mae"] == pytest.approx((10 + 5 + 10 + 10 + 20) / 5)


def test_reproducibility_across_repeated_runs() -> None:
    """10. Verify repeated rolling-origin runs produce identical predictions."""
    df = _make_synthetic_series(days=15, drop_timestamps=("2024-01-04 03:00:00",))
    eval_df = df.loc[df["timestamp"] >= pd.Timestamp("2024-01-10 00:00:00")].copy()

    forecasts_1, metrics_1 = evaluate_rolling_origin(df, eval_df)
    forecasts_2, metrics_2 = evaluate_rolling_origin(df, eval_df)

    pd.testing.assert_frame_equal(forecasts_1, forecasts_2)
    for key in (
        "total_forecast_count",
        "available_prediction_count",
        "available_actual_count",
        "evaluable_count",
        "prediction_coverage",
        "evaluation_coverage",
        "mae",
        "rmse",
        "peak_hour_mae",
        "peak_hour_evaluable_count",
    ):
        assert metrics_1[key] == metrics_2[key]


def test_metrics_edge_cases_empty_and_missing_columns() -> None:
    """Verify evaluation metrics handle empty DataFrames and missing required columns."""
    empty_df = pd.DataFrame(
        columns=["forecast_origin", "target_timestamp", "actual", "prediction", "prediction_available"]
    )
    empty_metrics = compute_forecast_metrics(empty_df, runtime_seconds=0.0)
    assert empty_metrics["total_forecast_count"] == 0
    assert empty_metrics["mae"] is None
    assert empty_metrics["prediction_coverage"] == 0.0

    with pytest.raises(ValueError, match="missing required columns"):
        compute_forecast_metrics(pd.DataFrame({"actual": [1.0]}))
