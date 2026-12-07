"""Deterministic Seasonal Naive 24-hour forecasting baseline."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
import time
from typing import Any, Iterable

import numpy as np
import pandas as pd

from src.data.load_data import load_config
from src.evaluation.metrics import compute_forecast_metrics, save_metrics_json
from src.features.feature_pipeline import build_horizon_timestamps, list_midnight_origins


class SeasonalNaiveForecaster:
    """Seasonal Naive baseline predicting ``cnt(t) = cnt(t - season_length_hours)``.

    Strictly uses only historical target observations prior to ``forecast_origin``.
    Missing historical timestamps remain unavailable (``prediction = NaN``,
    ``prediction_available = False``) and are never zero-filled or interpolated.
    """

    def __init__(
        self,
        season_length_hours: int = 168,
        horizon_hours: int = 24,
        model_name: str = "seasonal_naive",
        timestamp_col: str = "timestamp",
        target_col: str = "cnt",
    ) -> None:
        if season_length_hours <= 0:
            raise ValueError("season_length_hours must be positive.")
        if horizon_hours <= 0:
            raise ValueError("horizon_hours must be positive.")

        self.season_length_hours = int(season_length_hours)
        self.horizon_hours = int(horizon_hours)
        self.model_name = model_name
        self.timestamp_col = timestamp_col
        self.target_col = target_col
        self._history_series: pd.Series | None = None

    def fit(self, history_df: pd.DataFrame) -> SeasonalNaiveForecaster:
        """Validate and store historical target series without altering missing gaps.

        Only ``timestamp_col`` and ``target_col`` are retained; ``casual`` and
        ``registered`` are never read or stored.
        """
        missing = [
            col
            for col in (self.timestamp_col, self.target_col)
            if col not in history_df.columns
        ]
        if missing:
            raise ValueError(f"History DataFrame missing required columns: {missing}")

        ts = pd.to_datetime(history_df[self.timestamp_col], errors="raise")
        if ts.isna().any():
            raise ValueError(f"Column '{self.timestamp_col}' cannot contain NaT values.")
        if ts.duplicated().any():
            raise ValueError(
                f"Column '{self.timestamp_col}' must have unique timestamps."
            )

        target_values = pd.to_numeric(
            history_df[self.target_col], errors="raise"
        ).to_numpy(dtype="float64")
        if np.any(target_values[~np.isnan(target_values)] < 0):
            raise ValueError(f"Target column '{self.target_col}' cannot be negative.")

        series = pd.Series(
            target_values,
            index=pd.DatetimeIndex(ts),
            name=self.target_col,
        ).sort_index()
        self._history_series = series
        return self

    def predict(
        self,
        forecast_origin: pd.Timestamp | str,
        target_timestamps: Iterable[pd.Timestamp] | pd.DatetimeIndex | None = None,
    ) -> pd.DataFrame:
        """Generate 24 hourly predictions from ``forecast_origin`` using only prior history."""
        if self._history_series is None:
            raise RuntimeError("Model must be fitted before calling predict().")

        origin_ts = pd.Timestamp(forecast_origin)
        if target_timestamps is None:
            target_index = build_horizon_timestamps(
                origin_ts, horizon_hours=self.horizon_hours
            )
        else:
            target_index = pd.DatetimeIndex(
                pd.to_datetime(list(target_timestamps), errors="raise")
            )
            if len(target_index) != self.horizon_hours:
                raise ValueError(
                    f"Expected {self.horizon_hours} target timestamps, got {len(target_index)}."
                )

        if (target_index < origin_ts).any():
            raise ValueError("All target_timestamps must be >= forecast_origin.")

        # Strictly isolate observations strictly before forecast_origin
        strict_history = self._history_series.loc[self._history_series.index < origin_ts]

        source_timestamps = pd.DatetimeIndex(
            [ts - timedelta(hours=self.season_length_hours) for ts in target_index]
        )

        # Any source timestamp >= origin_ts is forbidden (e.g., if season_length_hours < horizon)
        allowed_source_mask = source_timestamps < origin_ts
        predictions = np.full(len(target_index), np.nan, dtype="float64")
        if allowed_source_mask.any() and not strict_history.empty:
            matched = strict_history.reindex(
                source_timestamps[allowed_source_mask]
            ).to_numpy(dtype="float64")
            predictions[allowed_source_mask] = matched

        prediction_available = np.isfinite(predictions)

        return pd.DataFrame(
            {
                "forecast_origin": pd.Series(
                    [origin_ts] * len(target_index), dtype="datetime64[ns]"
                ),
                "target_timestamp": pd.Series(target_index, dtype="datetime64[ns]"),
                "prediction": predictions,
                "model_name": self.model_name,
                "prediction_source_timestamp": pd.Series(
                    source_timestamps, dtype="datetime64[ns]"
                ),
                "prediction_available": prediction_available.astype(bool),
            }
        )

    def get_model_info(self) -> dict[str, Any]:
        """Return model metadata and configuration."""
        is_fitted = self._history_series is not None
        return {
            "model_name": self.model_name,
            "season_length_hours": self.season_length_hours,
            "horizon_hours": self.horizon_hours,
            "is_fitted": is_fitted,
            "history_observations": int(len(self._history_series))
            if self._history_series is not None and not self._history_series.empty
            else 0,
            "history_start": (
                self._history_series.index.min().strftime("%Y-%m-%d %H:%M:%S")
                if self._history_series is not None and not self._history_series.empty
                else None
            ),
            "history_end": (
                self._history_series.index.max().strftime("%Y-%m-%d %H:%M:%S")
                if self._history_series is not None and not self._history_series.empty
                else None
            ),
        }


def attach_actuals(
    predictions_df: pd.DataFrame,
    actuals_df: pd.DataFrame,
    timestamp_col: str = "timestamp",
    target_col: str = "cnt",
) -> pd.DataFrame:
    """Attach observed actuals AFTER prediction generation, keeping missing actuals as NaN."""
    if timestamp_col not in actuals_df.columns or target_col not in actuals_df.columns:
        raise ValueError(
            f"actuals_df must contain '{timestamp_col}' and '{target_col}'."
        )

    actual_lookup = actuals_df[[timestamp_col, target_col]].copy()
    actual_lookup[timestamp_col] = pd.to_datetime(
        actual_lookup[timestamp_col], errors="raise"
    )
    actual_lookup = actual_lookup.rename(
        columns={timestamp_col: "target_timestamp", target_col: "actual"}
    )
    actual_lookup["actual"] = pd.to_numeric(actual_lookup["actual"], errors="raise").astype(
        "float64"
    )

    merged = predictions_df.merge(
        actual_lookup,
        on="target_timestamp",
        how="left",
        validate="one_to_one",
    )
    ordered_cols = [
        "forecast_origin",
        "target_timestamp",
        "actual",
        "prediction",
        "model_name",
        "prediction_source_timestamp",
        "prediction_available",
    ]
    return merged[ordered_cols]


def evaluate_rolling_origin(
    history_pool_df: pd.DataFrame,
    evaluation_df: pd.DataFrame,
    season_length_hours: int = 168,
    horizon_hours: int = 24,
    timestamp_col: str = "timestamp",
    target_col: str = "cnt",
    origins: Iterable[pd.Timestamp | str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run rolling-origin midnight evaluation over ``evaluation_df``.

    Predictions are generated for all forecast origins before actuals are attached
    for evaluation. Unavailable predictions and unavailable actuals are preserved.
    """
    start_time = time.perf_counter()

    origin_list = (
        [pd.Timestamp(o) for o in origins]
        if origins is not None
        else list_midnight_origins(evaluation_df, timestamp_col=timestamp_col)
    )
    if not origin_list:
        raise ValueError("No forecast origins found in evaluation_df.")

    model = SeasonalNaiveForecaster(
        season_length_hours=season_length_hours,
        horizon_hours=horizon_hours,
        timestamp_col=timestamp_col,
        target_col=target_col,
    ).fit(history_pool_df)

    prediction_frames = [model.predict(origin_ts) for origin_ts in origin_list]
    predictions_only = pd.concat(prediction_frames, ignore_index=True)

    runtime_seconds = time.perf_counter() - start_time

    forecast_df = attach_actuals(
        predictions_df=predictions_only,
        actuals_df=evaluation_df,
        timestamp_col=timestamp_col,
        target_col=target_col,
    )

    metrics = compute_forecast_metrics(
        forecast_df=forecast_df,
        runtime_seconds=runtime_seconds,
    )
    metrics["model_info"] = model.get_model_info()
    return forecast_df, metrics


def run_seasonal_naive_pipeline(
    config_path: str | Path = "configs/config.yaml",
) -> dict[str, Any]:
    """Evaluate Seasonal Naive baseline on validation and test splits and save artifacts."""
    config = load_config(config_path)
    paths_cfg = config.get("paths", {})
    data_cfg = config.get("data", {})
    split_cfg = config.get("split", {})
    sn_cfg = config.get("models", {}).get("seasonal_naive", {})

    processed_dir = Path(paths_cfg.get("processed_dir", "data/processed"))
    forecasts_dir = Path(paths_cfg.get("forecasts_dir", "artifacts/forecasts"))
    metrics_dir = Path(paths_cfg.get("metrics_dir", "artifacts/metrics"))

    timestamp_col = data_cfg.get("timestamp_col", "timestamp")
    target_col = data_cfg.get("target_col", "cnt")
    season_length_hours = int(sn_cfg.get("season_length_hours", 168))
    horizon_hours = int(split_cfg.get("horizon_hours", 24))

    train_df = pd.read_parquet(processed_dir / "train.parquet")
    val_df = pd.read_parquet(processed_dir / "validation.parquet")
    test_df = pd.read_parquet(processed_dir / "test.parquet")

    # Validation rolling-origin evaluation (history pool = train + validation, strictly < origin)
    train_val_df = pd.concat([train_df, val_df], ignore_index=True)
    val_forecasts, val_metrics = evaluate_rolling_origin(
        history_pool_df=train_val_df,
        evaluation_df=val_df,
        season_length_hours=season_length_hours,
        horizon_hours=horizon_hours,
        timestamp_col=timestamp_col,
        target_col=target_col,
    )
    val_metrics["split"] = "validation"

    # Test rolling-origin evaluation (final holdout; history pool = train + val + test, strictly < origin)
    full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    test_forecasts, test_metrics = evaluate_rolling_origin(
        history_pool_df=full_df,
        evaluation_df=test_df,
        season_length_hours=season_length_hours,
        horizon_hours=horizon_hours,
        timestamp_col=timestamp_col,
        target_col=target_col,
    )
    test_metrics["split"] = "test"

    forecasts_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    val_forecast_path = forecasts_dir / "seasonal_naive_validation.parquet"
    test_forecast_path = forecasts_dir / "seasonal_naive_test.parquet"
    val_metrics_path = metrics_dir / "seasonal_naive_validation.json"
    test_metrics_path = metrics_dir / "seasonal_naive_test.json"

    val_forecasts.to_parquet(val_forecast_path, index=False)
    test_forecasts.to_parquet(test_forecast_path, index=False)
    save_metrics_json(val_metrics, val_metrics_path)
    save_metrics_json(test_metrics, test_metrics_path)

    return {
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "paths": {
            "validation_forecasts": str(val_forecast_path),
            "test_forecasts": str(test_forecast_path),
            "validation_metrics": str(val_metrics_path),
            "test_metrics": str(test_metrics_path),
        },
    }


if __name__ == "__main__":
    results = run_seasonal_naive_pipeline()
    print("Validation Metrics:", results["validation_metrics"])
    print("Test Metrics (Final Holdout):", results["test_metrics"])
    print("Saved Paths:", results["paths"])
