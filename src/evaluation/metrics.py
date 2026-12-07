"""Evaluation metrics for 24-hour rolling-origin bike-share demand forecasting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def compute_forecast_metrics(
    forecast_df: pd.DataFrame,
    runtime_seconds: float | None = None,
    top_k_peak_hours: int = 3,
    actual_col: str = "actual",
    prediction_col: str = "prediction",
    available_col: str = "prediction_available",
    origin_col: str = "forecast_origin",
    timestamp_col: str = "target_timestamp",
) -> dict[str, Any]:
    """Compute coverage-aware forecasting metrics without imputing missing values.

    Definitions:
    - ``total_forecast_count``: total expected forecast rows.
    - ``available_prediction_count``: rows with a valid finite prediction.
    - ``available_actual_count``: rows with a valid finite actual demand value.
    - ``evaluable_count``: rows where both prediction and actual are valid.
    - ``prediction_coverage``: ``available_prediction_count / total_forecast_count``.
    - ``evaluation_coverage``: ``evaluable_count / total_forecast_count``.
    - ``mae`` / ``rmse``: computed strictly over evaluable rows.
    - ``peak_hour_mae``: MAE across the top ``top_k_peak_hours`` actual-demand
      hours per forecast day among those with valid predictions and actuals.
    """
    required_cols = {actual_col, prediction_col, origin_col, timestamp_col}
    missing_cols = sorted(required_cols - set(forecast_df.columns))
    if missing_cols:
        raise ValueError(f"Forecast DataFrame missing required columns: {missing_cols}")

    total_forecast_count = int(len(forecast_df))
    if total_forecast_count == 0:
        return {
            "total_forecast_count": 0,
            "available_prediction_count": 0,
            "available_actual_count": 0,
            "evaluable_count": 0,
            "missing_prediction_count": 0,
            "missing_actual_count": 0,
            "prediction_coverage": 0.0,
            "evaluation_coverage": 0.0,
            "mae": None,
            "rmse": None,
            "peak_hour_mae": None,
            "peak_hour_evaluable_count": 0,
            "peak_hour_total_count": 0,
            "runtime_seconds": float(runtime_seconds) if runtime_seconds is not None else None,
        }

    df = forecast_df.copy()
    actual_vals = pd.to_numeric(df[actual_col], errors="coerce").to_numpy(dtype="float64")
    pred_vals = pd.to_numeric(df[prediction_col], errors="coerce").to_numpy(dtype="float64")

    pred_valid = np.isfinite(pred_vals)
    if available_col in df.columns:
        pred_valid = pred_valid & df[available_col].fillna(False).to_numpy(dtype=bool)

    actual_valid = np.isfinite(actual_vals)
    evaluable_mask = pred_valid & actual_valid

    available_prediction_count = int(np.sum(pred_valid))
    available_actual_count = int(np.sum(actual_valid))
    evaluable_count = int(np.sum(evaluable_mask))

    prediction_coverage = float(available_prediction_count / total_forecast_count)
    evaluation_coverage = float(evaluable_count / total_forecast_count)

    if evaluable_count > 0:
        errors = actual_vals[evaluable_mask] - pred_vals[evaluable_mask]
        mae: float | None = float(np.mean(np.abs(errors)))
        rmse: float | None = float(np.sqrt(np.mean(errors ** 2)))
    else:
        mae = None
        rmse = None

    # Peak-hour MAE: top-k actual-demand hours per forecast day, evaluated where
    # both actual and prediction are valid.
    df["_actual_num"] = actual_vals
    df["_pred_num"] = pred_vals
    df["_evaluable"] = evaluable_mask
    df["_actual_valid"] = actual_valid
    df["_day"] = pd.to_datetime(df[origin_col]).dt.normalize()

    valid_actual_rows = df.loc[df["_actual_valid"]].sort_values(
        ["_day", "_actual_num", timestamp_col],
        ascending=[True, False, True],
        kind="mergesort",
    )
    peak_rows = valid_actual_rows.groupby("_day", sort=True).head(top_k_peak_hours)
    peak_hour_total_count = int(len(peak_rows))
    evaluable_peak_rows = peak_rows.loc[peak_rows["_evaluable"]]
    peak_hour_evaluable_count = int(len(evaluable_peak_rows))

    if peak_hour_evaluable_count > 0:
        peak_errors = (
            evaluable_peak_rows["_actual_num"].to_numpy(dtype="float64")
            - evaluable_peak_rows["_pred_num"].to_numpy(dtype="float64")
        )
        peak_hour_mae: float | None = float(np.mean(np.abs(peak_errors)))
    else:
        peak_hour_mae = None

    return {
        "total_forecast_count": total_forecast_count,
        "available_prediction_count": available_prediction_count,
        "available_actual_count": available_actual_count,
        "evaluable_count": evaluable_count,
        "missing_prediction_count": total_forecast_count - available_prediction_count,
        "missing_actual_count": total_forecast_count - available_actual_count,
        "prediction_coverage": round(prediction_coverage, 6),
        "evaluation_coverage": round(evaluation_coverage, 6),
        "mae": round(mae, 6) if mae is not None else None,
        "rmse": round(rmse, 6) if rmse is not None else None,
        "peak_hour_mae": round(peak_hour_mae, 6) if peak_hour_mae is not None else None,
        "peak_hour_evaluable_count": peak_hour_evaluable_count,
        "peak_hour_total_count": peak_hour_total_count,
        "runtime_seconds": round(float(runtime_seconds), 6)
        if runtime_seconds is not None
        else None,
    }


def save_metrics_json(metrics: dict[str, Any], output_path: str | Path) -> Path:
    """Persist evaluation metrics dictionary as formatted JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return path
