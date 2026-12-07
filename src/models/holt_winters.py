"""State-space Holt-Winters 24-hour forecasting model and tuning pipeline."""

from __future__ import annotations

from datetime import timedelta
import json
from pathlib import Path
import time
from typing import Any, Iterable, Sequence
import warnings

import joblib
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.exponential_smoothing import (
    ExponentialSmoothing as StateSpaceExponentialSmoothing,
)

from src.data.load_data import load_config
from src.evaluation.metrics import compute_forecast_metrics, save_metrics_json
from src.features.feature_pipeline import build_horizon_timestamps, list_midnight_origins
from src.models.lightgbm_model import attach_actuals_for_evaluation, build_model_comparison_table

DEFAULT_HW_TUNING_CONFIGS: tuple[dict[str, Any], ...] = (
    {
        "name": "Config A",
        "trend": True,
        "damped_trend": False,
        "seasonal": "add",
        "seasonal_periods": 168,
    },
    {
        "name": "Config B",
        "trend": True,
        "damped_trend": True,
        "seasonal": "add",
        "seasonal_periods": 168,
    },
    {
        "name": "Config C",
        "trend": False,
        "damped_trend": False,
        "seasonal": "add",
        "seasonal_periods": 168,
    },
)


def compute_nan_safe_initial_states(
    series: pd.Series,
    seasonal_periods: int = 168,
    has_trend: bool = True,
) -> tuple[float, float | None, np.ndarray]:
    """Compute NaN-safe initial level, trend, and seasonal states.

    Missing timestamps in ``series`` remain ``NaN`` and are never replaced with
    zero or interpolated. The initial seasonal vector is returned in
    Statsmodels state-space ``initialization_method="known"`` order
    (``[L0, L1, ..., L_{m-1}]``, i.e. reversed relative to ``t=0..m-1``).
    """
    vals = series.to_numpy(dtype="float64")
    if len(vals) < seasonal_periods:
        raise ValueError(
            f"Series length ({len(vals)}) must be at least one seasonal cycle ({seasonal_periods})."
        )

    valid_vals = vals[np.isfinite(vals)]
    if len(valid_vals) == 0:
        raise ValueError("Cannot initialize states from an all-NaN series.")

    first_block = vals[: min(len(vals), 2 * seasonal_periods)]
    init_level = (
        float(np.nanmean(first_block))
        if np.isfinite(first_block).any()
        else float(np.nanmean(vals))
    )

    n_cycles = len(vals) // seasonal_periods
    trimmed = vals[: n_cycles * seasonal_periods].reshape(n_cycles, seasonal_periods)

    # Compute mean deviation per seasonal slot using only available observations
    cycle_means = np.nanmean(trimmed, axis=1, keepdims=True)
    overall_mean = float(np.nanmean(trimmed))
    cycle_means = np.where(np.isfinite(cycle_means), cycle_means, overall_mean)
    detrended = trimmed - cycle_means

    seasonal_profile = np.full(seasonal_periods, 0.0, dtype="float64")
    for slot in range(seasonal_periods):
        col_vals = detrended[:, slot]
        finite_mask = np.isfinite(col_vals)
        if finite_mask.any():
            seasonal_profile[slot] = float(np.mean(col_vals[finite_mask]))

    seasonal_profile -= float(np.mean(seasonal_profile))
    # Reverse to match statsmodels statespace [L0, L1, ..., L_{m-1}] ordering
    initial_seasonal = seasonal_profile[::-1].copy()

    initial_trend: float | None = None
    if has_trend:
        if n_cycles >= 2:
            diffs = np.nanmean(trimmed[1:] - trimmed[:-1], axis=1)
            finite_diffs = diffs[np.isfinite(diffs)]
            initial_trend = (
                float(np.mean(finite_diffs) / seasonal_periods)
                if len(finite_diffs) > 0
                else 0.0
            )
        else:
            initial_trend = 0.0

    return init_level, initial_trend, initial_seasonal


class HoltWintersForecaster:
    """Missing-aware state-space Holt-Winters forecaster with 168h seasonality.

    Uses ``statsmodels.tsa.statespace.exponential_smoothing.ExponentialSmoothing``,
    which propagates Kalman-filter states natively across missing (``NaN``) hourly
    observations without zero-filling, dropping timestamps, or interpolating.
    """

    def __init__(
        self,
        trend: bool = True,
        damped_trend: bool = False,
        seasonal: str = "add",
        seasonal_periods: int = 168,
        horizon_hours: int = 24,
        history_window_days: int | None = 42,
        min_history_hours: int = 336,
        min_non_missing_observations: int = 168,
        maxiter: int = 15,
        timestamp_col: str = "timestamp",
        target_col: str = "cnt",
        model_name: str = "holt_winters",
        config_label: str | None = None,
    ) -> None:
        if seasonal != "add":
            raise ValueError(
                "Only additive seasonality ('add') is supported by state-space Holt-Winters."
            )
        if damped_trend and not trend:
            raise ValueError("damped_trend=True requires trend=True.")
        if seasonal_periods <= 1:
            raise ValueError("seasonal_periods must be > 1.")
        if horizon_hours <= 0:
            raise ValueError("horizon_hours must be positive.")
        if min_history_hours < seasonal_periods:
            raise ValueError("min_history_hours must be >= seasonal_periods.")

        self.trend = bool(trend)
        self.damped_trend = bool(damped_trend)
        self.seasonal = seasonal
        self.seasonal_periods = int(seasonal_periods)
        self.horizon_hours = int(horizon_hours)
        self.history_window_days = (
            int(history_window_days) if history_window_days is not None else None
        )
        self.min_history_hours = int(min_history_hours)
        self.min_non_missing_observations = int(min_non_missing_observations)
        self.maxiter = int(maxiter)
        self.timestamp_col = timestamp_col
        self.target_col = target_col
        self.model_name = model_name
        self.config_label = config_label

        self.results_: Any = None
        self.learned_params_: np.ndarray | None = None
        self.learned_param_names_: list[str] = []
        self.fit_succeeded_: bool = False
        self.failure_reason_: str | None = None
        self.history_start_: pd.Timestamp | None = None
        self.history_end_: pd.Timestamp | None = None
        self.history_grid_length_: int = 0
        self.history_observed_count_: int = 0
        self.history_missing_count_: int = 0
        self.fit_runtime_seconds_: float | None = None
        self.last_predict_runtime_seconds_: float | None = None

    def _prepare_regular_hourly_series(
        self,
        history_df: pd.DataFrame,
        cutoff_origin: pd.Timestamp | None = None,
    ) -> pd.Series:
        """Build a regular ``1h`` series preserving missing timestamps as ``NaN``."""
        missing_cols = [
            c for c in (self.timestamp_col, self.target_col) if c not in history_df.columns
        ]
        if missing_cols:
            raise ValueError(f"History DataFrame missing required columns: {missing_cols}")

        ts = pd.to_datetime(history_df[self.timestamp_col], errors="raise")
        if ts.isna().any():
            raise ValueError(f"Column '{self.timestamp_col}' cannot contain NaT.")

        vals = pd.to_numeric(history_df[self.target_col], errors="raise").to_numpy(
            dtype="float64"
        )
        raw_series = pd.Series(vals, index=pd.DatetimeIndex(ts), name=self.target_col)
        if raw_series.index.duplicated().any():
            raise ValueError(
                f"Column '{self.timestamp_col}' must have unique timestamps."
            )
        raw_series = raw_series.sort_index()

        if cutoff_origin is not None:
            raw_series = raw_series.loc[raw_series.index < cutoff_origin]

        if raw_series.empty:
            return pd.Series(dtype="float64")

        grid_end = (
            cutoff_origin - timedelta(hours=1)
            if cutoff_origin is not None
            else raw_series.index.max()
        )
        grid_start = raw_series.index.min()

        if self.history_window_days is not None:
            window_start = grid_end - timedelta(hours=self.history_window_days * 24 - 1)
            if window_start > grid_start:
                grid_start = window_start

        full_index = pd.date_range(start=grid_start, end=grid_end, freq="h")
        # Missing hours remain NaN; never zero-filled or interpolated
        regular_series = raw_series.reindex(full_index)
        return regular_series

    def fit(
        self,
        history_df: pd.DataFrame,
        cutoff_origin: pd.Timestamp | str | None = None,
        fixed_params: Sequence[float] | np.ndarray | None = None,
    ) -> HoltWintersForecaster:
        """Fit state-space Holt-Winters on historical data strictly prior to cutoff."""
        start_time = time.perf_counter()
        self.results_ = None
        self.fit_succeeded_ = False
        self.failure_reason_ = None

        cutoff_ts = pd.Timestamp(cutoff_origin) if cutoff_origin is not None else None
        series = self._prepare_regular_hourly_series(history_df, cutoff_origin=cutoff_ts)

        if series.empty:
            self.history_grid_length_ = 0
            self.history_observed_count_ = 0
            self.history_missing_count_ = 0
            self.history_start_ = None
            self.history_end_ = None
            self.failure_reason_ = "Insufficient history: no observations prior to origin."
            self.fit_runtime_seconds_ = time.perf_counter() - start_time
            return self

        self.history_start_ = pd.Timestamp(series.index.min())
        self.history_end_ = pd.Timestamp(series.index.max())
        self.history_grid_length_ = int(len(series))
        self.history_observed_count_ = int(series.notna().sum())
        self.history_missing_count_ = int(series.isna().sum())

        if self.history_grid_length_ < self.min_history_hours:
            self.failure_reason_ = (
                f"Insufficient history: {self.history_grid_length_}h available, "
                f"minimum required is {self.min_history_hours}h."
            )
            self.fit_runtime_seconds_ = time.perf_counter() - start_time
            return self

        if self.history_observed_count_ < self.min_non_missing_observations:
            self.failure_reason_ = (
                f"Insufficient non-missing observations: {self.history_observed_count_} available, "
                f"minimum required is {self.min_non_missing_observations}."
            )
            self.fit_runtime_seconds_ = time.perf_counter() - start_time
            return self

        try:
            init_level, init_trend, init_seasonal = compute_nan_safe_initial_states(
                series=series,
                seasonal_periods=self.seasonal_periods,
                has_trend=self.trend,
            )
            init_kwargs: dict[str, Any] = {
                "initialization_method": "known",
                "initial_level": init_level,
                "initial_seasonal": init_seasonal,
            }
            if self.trend:
                init_kwargs["initial_trend"] = init_trend

            model = StateSpaceExponentialSmoothing(
                series,
                trend=self.trend,
                damped_trend=self.damped_trend,
                seasonal=self.seasonal_periods,
                **init_kwargs,
            )

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if fixed_params is not None:
                    res = model.filter(np.asarray(fixed_params, dtype="float64"))
                else:
                    res = model.fit(disp=False, maxiter=self.maxiter)

            self.results_ = res
            self.learned_params_ = np.asarray(res.params, dtype="float64").copy()
            self.learned_param_names_ = list(model.param_names)
            self.fit_succeeded_ = True
        except Exception as exc:  # noqa: BLE001
            self.results_ = None
            self.fit_succeeded_ = False
            self.failure_reason_ = f"Model fit failed: {type(exc).__name__}: {exc}"

        self.fit_runtime_seconds_ = time.perf_counter() - start_time
        return self

    def predict(
        self,
        forecast_origin: pd.Timestamp | str,
        target_timestamps: Iterable[pd.Timestamp] | pd.DatetimeIndex | None = None,
    ) -> pd.DataFrame:
        """Forecast the next 24 hours from ``forecast_origin`` using the fitted model."""
        start_time = time.perf_counter()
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

        if not self.fit_succeeded_ or self.results_ is None:
            preds = np.full(self.horizon_hours, np.nan, dtype="float64")
            self.last_predict_runtime_seconds_ = time.perf_counter() - start_time
            return pd.DataFrame(
                {
                    "forecast_origin": pd.Series(
                        [origin_ts] * self.horizon_hours, dtype="datetime64[ns]"
                    ),
                    "target_timestamp": pd.Series(target_index, dtype="datetime64[ns]"),
                    "prediction": preds,
                    "model_name": self.model_name,
                    "prediction_available": np.zeros(self.horizon_hours, dtype=bool),
                }
            )

        if self.history_end_ is not None and self.history_end_ >= origin_ts:
            raise ValueError(
                f"Fitted history end ({self.history_end_}) must be strictly before "
                f"forecast_origin ({origin_ts})."
            )

        # Ensure horizon covers from history_end + 1h through target_index.max()
        expected_first = self.history_end_ + timedelta(hours=1)
        steps_needed = int(
            (target_index.max() - self.history_end_).total_seconds() // 3600
        )
        if steps_needed <= 0 or target_index[0] != expected_first:
            raise ValueError(
                f"Target horizon starting at {target_index[0]} does not immediately "
                f"follow fitted history end {self.history_end_}."
            )

        raw_fc = np.asarray(self.results_.forecast(steps_needed), dtype="float64")
        preds = raw_fc[: self.horizon_hours]
        prediction_available = np.isfinite(preds)
        self.last_predict_runtime_seconds_ = time.perf_counter() - start_time

        return pd.DataFrame(
            {
                "forecast_origin": pd.Series(
                    [origin_ts] * self.horizon_hours, dtype="datetime64[ns]"
                ),
                "target_timestamp": pd.Series(target_index, dtype="datetime64[ns]"),
                "prediction": preds,
                "model_name": self.model_name,
                "prediction_available": prediction_available.astype(bool),
            }
        )

    def get_model_info(self) -> dict[str, Any]:
        """Return Holt-Winters specification, initialization, and fitted parameter info."""
        params_dict = (
            {
                name: float(val)
                for name, val in zip(self.learned_param_names_, self.learned_params_)
            }
            if self.learned_params_ is not None and self.learned_param_names_
            else None
        )
        return {
            "model_name": self.model_name,
            "config_label": self.config_label,
            "implementation": "statsmodels.tsa.statespace.exponential_smoothing.ExponentialSmoothing",
            "trend": "add" if self.trend else None,
            "damped_trend": self.damped_trend,
            "seasonal": self.seasonal,
            "seasonal_periods": self.seasonal_periods,
            "horizon_hours": self.horizon_hours,
            "initialization_method": "known (nan-safe cycle decomposition)",
            "missing_data_strategy": "kalman_filter_preserve_nan",
            "history_window_days": self.history_window_days,
            "min_history_hours": self.min_history_hours,
            "min_non_missing_observations": self.min_non_missing_observations,
            "fit_succeeded": self.fit_succeeded_,
            "failure_reason": self.failure_reason_,
            "history_start": (
                self.history_start_.strftime("%Y-%m-%d %H:%M:%S")
                if self.history_start_ is not None
                else None
            ),
            "history_end": (
                self.history_end_.strftime("%Y-%m-%d %H:%M:%S")
                if self.history_end_ is not None
                else None
            ),
            "history_grid_length": self.history_grid_length_,
            "history_observed_count": self.history_observed_count_,
            "history_missing_count": self.history_missing_count_,
            "learned_parameters": params_dict,
        }

    def save(
        self,
        model_path: str | Path,
        config_path: str | Path | None = None,
    ) -> tuple[Path, Path | None]:
        """Persist fitted HoltWintersForecaster with a portable joblib payload."""
        if not self.fit_succeeded_ or self.results_ is None:
            raise RuntimeError("Cannot save an unfitted or failed HoltWintersForecaster.")

        m_path = Path(model_path)
        m_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": 1,
            "init_params": {
                "trend": self.trend,
                "damped_trend": self.damped_trend,
                "seasonal": self.seasonal,
                "seasonal_periods": self.seasonal_periods,
                "horizon_hours": self.horizon_hours,
                "history_window_days": self.history_window_days,
                "min_history_hours": self.min_history_hours,
                "min_non_missing_observations": self.min_non_missing_observations,
                "maxiter": self.maxiter,
                "timestamp_col": self.timestamp_col,
                "target_col": self.target_col,
                "model_name": self.model_name,
                "config_label": self.config_label,
            },
            "results": self.results_,
            "learned_params": self.learned_params_,
            "learned_param_names": list(self.learned_param_names_),
            "fit_succeeded": self.fit_succeeded_,
            "failure_reason": self.failure_reason_,
            "history_start": self.history_start_,
            "history_end": self.history_end_,
            "history_grid_length": self.history_grid_length_,
            "history_observed_count": self.history_observed_count_,
            "history_missing_count": self.history_missing_count_,
            "fit_runtime_seconds": self.fit_runtime_seconds_,
        }
        joblib.dump(payload, m_path)

        c_path: Path | None = None
        if config_path is not None:
            c_path = Path(config_path)
            c_path.parent.mkdir(parents=True, exist_ok=True)
            c_path.write_text(
                json.dumps(self.get_model_config(), indent=2) + "\n",
                encoding="utf-8",
            )
        return m_path, c_path

    def get_model_config(self) -> dict[str, Any]:
        """Alias for ``get_model_info()`` consistent with LightGBMForecaster."""
        return self.get_model_info()

    @classmethod
    def load(cls, model_path: str | Path) -> HoltWintersForecaster:
        """Load a persisted ``HoltWintersForecaster`` from disk."""
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Holt-Winters model file not found: {path}")
        loaded = joblib.load(path)
        if isinstance(loaded, dict) and "results" in loaded and "init_params" in loaded:
            instance = cls(**loaded["init_params"])
            instance.results_ = loaded["results"]
            instance.learned_params_ = loaded.get("learned_params")
            instance.learned_param_names_ = list(loaded.get("learned_param_names", []))
            instance.fit_succeeded_ = bool(loaded.get("fit_succeeded", True))
            instance.failure_reason_ = loaded.get("failure_reason")
            instance.history_start_ = loaded.get("history_start")
            instance.history_end_ = loaded.get("history_end")
            instance.history_grid_length_ = int(loaded.get("history_grid_length", 0))
            instance.history_observed_count_ = int(loaded.get("history_observed_count", 0))
            instance.history_missing_count_ = int(loaded.get("history_missing_count", 0))
            instance.fit_runtime_seconds_ = loaded.get("fit_runtime_seconds")
            return instance
        if isinstance(loaded, cls):
            return loaded
        raise TypeError(
            f"Expected HoltWintersForecaster or payload dict, loaded {type(loaded).__name__}"
        )


def reconstruct_holt_winters_from_metrics_json(
    metrics_json_path: str | Path,
    history_df: pd.DataFrame,
    forecast_origin: pd.Timestamp | str,
    timestamp_col: str = "timestamp",
    target_col: str = "cnt",
) -> HoltWintersForecaster:
    """Restore a HoltWintersForecaster from saved metrics JSON metadata + prior history."""
    payload = json.loads(Path(metrics_json_path).read_text(encoding="utf-8"))
    info = payload["model_info"]
    learned = info.get("learned_parameters") or {}

    has_trend = info.get("trend") == "add"
    damped = bool(info.get("damped_trend", False))
    params: list[float] = [float(learned["smoothing_level"])]
    if has_trend:
        params.append(float(learned["smoothing_trend"]))
    params.append(float(learned["smoothing_seasonal"]))
    if damped and "damping_trend" in learned:
        params.append(float(learned["damping_trend"]))

    return HoltWintersForecaster(
        trend=has_trend,
        damped_trend=damped,
        seasonal=str(info.get("seasonal", "add")),
        seasonal_periods=int(info.get("seasonal_periods", 168)),
        horizon_hours=int(info.get("horizon_hours", 24)),
        history_window_days=info.get("history_window_days"),
        min_history_hours=int(info.get("min_history_hours", 336)),
        min_non_missing_observations=int(info.get("min_non_missing_observations", 168)),
        timestamp_col=timestamp_col,
        target_col=target_col,
        config_label=info.get("config_label"),
    ).fit(history_df, cutoff_origin=forecast_origin, fixed_params=params)


def evaluate_holt_winters_rolling_origin(
    history_pool_df: pd.DataFrame,
    evaluation_df: pd.DataFrame,
    trend: bool = True,
    damped_trend: bool = False,
    seasonal: str = "add",
    seasonal_periods: int = 168,
    horizon_hours: int = 24,
    history_window_days: int | None = 42,
    min_history_hours: int = 336,
    min_non_missing_observations: int = 168,
    maxiter: int = 15,
    learned_params: Sequence[float] | np.ndarray | None = None,
    config_label: str | None = None,
    timestamp_col: str = "timestamp",
    target_col: str = "cnt",
    origins: Iterable[pd.Timestamp | str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run rolling-origin midnight evaluation strictly using history < each origin.

    If ``learned_params`` is provided (e.g., fitted strictly on training data),
    each origin re-filters the state-space model up to ``origin - 1h`` using those
    frozen parameters; otherwise MLE fitting runs at each origin.
    """
    origin_list = (
        [pd.Timestamp(o) for o in origins]
        if origins is not None
        else list_midnight_origins(evaluation_df, timestamp_col=timestamp_col)
    )
    if not origin_list:
        raise ValueError("No forecast origins found in evaluation_df.")

    total_fit_time = 0.0
    total_predict_time = 0.0
    fit_failures: list[dict[str, str]] = []
    prediction_frames: list[pd.DataFrame] = []
    last_successful_info: dict[str, Any] | None = None

    ts_series = pd.to_datetime(history_pool_df[timestamp_col], errors="raise")

    for origin_ts in origin_list:
        strict_history = history_pool_df.loc[ts_series < origin_ts]
        model = HoltWintersForecaster(
            trend=trend,
            damped_trend=damped_trend,
            seasonal=seasonal,
            seasonal_periods=seasonal_periods,
            horizon_hours=horizon_hours,
            history_window_days=history_window_days,
            min_history_hours=min_history_hours,
            min_non_missing_observations=min_non_missing_observations,
            maxiter=maxiter,
            timestamp_col=timestamp_col,
            target_col=target_col,
            config_label=config_label,
        )
        model.fit(
            strict_history,
            cutoff_origin=origin_ts,
            fixed_params=learned_params,
        )
        total_fit_time += model.fit_runtime_seconds_ or 0.0

        if not model.fit_succeeded_:
            fit_failures.append(
                {
                    "forecast_origin": origin_ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "reason": model.failure_reason_ or "Unknown fit failure",
                }
            )
        else:
            last_successful_info = model.get_model_info()

        preds = model.predict(origin_ts)
        total_predict_time += model.last_predict_runtime_seconds_ or 0.0
        prediction_frames.append(preds)

    predictions_only = pd.concat(prediction_frames, ignore_index=True)

    forecast_df = attach_actuals_for_evaluation(
        predictions_df=predictions_only,
        actuals_df=evaluation_df[[timestamp_col, target_col]].rename(
            columns={timestamp_col: "target_timestamp"}
        ),
        timestamp_col="target_timestamp",
        actual_col=target_col,
    )

    total_runtime = total_fit_time + total_predict_time
    metrics = compute_forecast_metrics(
        forecast_df=forecast_df,
        runtime_seconds=total_runtime,
    )
    metrics["fit_runtime_seconds"] = round(total_fit_time, 6)
    metrics["forecast_runtime_seconds"] = round(total_predict_time, 6)
    metrics["fit_failure_count"] = len(fit_failures)
    metrics["fit_failures"] = fit_failures
    metrics["model_info"] = last_successful_info or {
        "model_name": "holt_winters",
        "config_label": config_label,
        "trend": "add" if trend else None,
        "damped_trend": damped_trend,
        "seasonal": seasonal,
        "seasonal_periods": seasonal_periods,
        "fit_succeeded": False,
    }
    return forecast_df, metrics


def tune_holt_winters_on_validation(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    tuning_configs: Sequence[dict[str, Any]] = DEFAULT_HW_TUNING_CONFIGS,
    horizon_hours: int = 24,
    history_window_days: int | None = 42,
    min_history_hours: int = 336,
    min_non_missing_observations: int = 168,
    maxiter: int = 15,
    timestamp_col: str = "timestamp",
    target_col: str = "cnt",
) -> tuple[
    pd.DataFrame,
    dict[str, Any],
    np.ndarray,
    pd.DataFrame,
    dict[str, Any],
]:
    """Tune Holt-Winters configurations strictly on validation data using MAE.

    Smoothing parameters for each candidate are estimated strictly on ``train_df``
    before rolling-origin evaluation on ``val_df``. Test data is never accepted.
    """
    if not tuning_configs:
        raise ValueError("tuning_configs cannot be empty.")

    train_val_pool = pd.concat([train_df, val_df], ignore_index=True)
    tuning_rows: list[dict[str, Any]] = []
    candidates: list[
        tuple[dict[str, Any], np.ndarray | None, pd.DataFrame, dict[str, Any]]
    ] = []

    for idx, cfg in enumerate(tuning_configs):
        label = str(cfg.get("name", f"Config {idx + 1}"))
        trend = bool(cfg["trend"])
        damped_trend = bool(cfg["damped_trend"])
        seasonal = str(cfg.get("seasonal", "add"))
        seasonal_periods = int(cfg.get("seasonal_periods", 168))

        # Fit smoothing hyperparameters strictly on training split
        base_model = HoltWintersForecaster(
            trend=trend,
            damped_trend=damped_trend,
            seasonal=seasonal,
            seasonal_periods=seasonal_periods,
            horizon_hours=horizon_hours,
            history_window_days=history_window_days,
            min_history_hours=min_history_hours,
            min_non_missing_observations=min_non_missing_observations,
            maxiter=maxiter,
            timestamp_col=timestamp_col,
            target_col=target_col,
            config_label=label,
        ).fit(train_df)

        if not base_model.fit_succeeded_ or base_model.learned_params_ is None:
            raise RuntimeError(
                f"Training fit failed for {label}: {base_model.failure_reason_}"
            )

        learned_params = base_model.learned_params_.copy()
        param_fit_time = base_model.fit_runtime_seconds_ or 0.0

        val_forecasts, val_metrics = evaluate_holt_winters_rolling_origin(
            history_pool_df=train_val_pool,
            evaluation_df=val_df,
            trend=trend,
            damped_trend=damped_trend,
            seasonal=seasonal,
            seasonal_periods=seasonal_periods,
            horizon_hours=horizon_hours,
            history_window_days=history_window_days,
            min_history_hours=min_history_hours,
            min_non_missing_observations=min_non_missing_observations,
            maxiter=maxiter,
            learned_params=learned_params,
            config_label=label,
            timestamp_col=timestamp_col,
            target_col=target_col,
        )

        # Include parameter estimation time in reported fit runtime
        total_fit_time = param_fit_time + float(val_metrics["fit_runtime_seconds"])
        total_runtime = total_fit_time + float(val_metrics["forecast_runtime_seconds"])
        val_metrics["param_estimation_runtime_seconds"] = round(param_fit_time, 6)
        val_metrics["fit_runtime_seconds"] = round(total_fit_time, 6)
        val_metrics["runtime_seconds"] = round(total_runtime, 6)

        tuning_rows.append(
            {
                "config_name": label,
                "trend": "add" if trend else "none",
                "damped_trend": damped_trend,
                "seasonal": seasonal,
                "seasonal_periods": seasonal_periods,
                "initialization_method": "known (nan-safe)",
                "mae": val_metrics["mae"],
                "rmse": val_metrics["rmse"],
                "peak_hour_mae": val_metrics["peak_hour_mae"],
                "peak_hour_evaluable_count": val_metrics["peak_hour_evaluable_count"],
                "prediction_coverage": val_metrics["prediction_coverage"],
                "evaluation_coverage": val_metrics["evaluation_coverage"],
                "fit_runtime_seconds": val_metrics["fit_runtime_seconds"],
                "forecast_runtime_seconds": val_metrics["forecast_runtime_seconds"],
                "runtime_seconds": val_metrics["runtime_seconds"],
                "fit_failure_count": val_metrics["fit_failure_count"],
                "selected": False,
            }
        )
        candidates.append((dict(cfg), learned_params, val_forecasts, val_metrics))

    best_idx = min(
        range(len(candidates)),
        key=lambda i: (
            candidates[i][3]["mae"]
            if candidates[i][3]["mae"] is not None
            else float("inf"),
            candidates[i][3]["rmse"]
            if candidates[i][3]["rmse"] is not None
            else float("inf"),
            i,
        ),
    )

    tuning_df = pd.DataFrame(tuning_rows)
    tuning_df.loc[best_idx, "selected"] = True

    best_cfg, best_params, best_val_forecasts, best_val_metrics = candidates[best_idx]
    best_val_metrics = dict(best_val_metrics)
    best_val_metrics["split"] = "validation"
    return tuning_df, best_cfg, best_params, best_val_forecasts, best_val_metrics


def add_common_subset_metrics(
    comparison_df: pd.DataFrame,
    model_forecasts: Sequence[tuple[str, pd.DataFrame]],
) -> pd.DataFrame:
    """Append common-subset MAE, RMSE, and Peak-hour MAE across all compared models."""
    names = [name for name, _ in model_forecasts]
    frames = [df for _, df in model_forecasts]

    common_mask = np.ones(len(frames[0]), dtype=bool)
    for df in frames:
        pred_ok = df["prediction_available"].to_numpy(dtype=bool) & np.isfinite(
            df["prediction"].to_numpy(dtype="float64")
        )
        act_ok = np.isfinite(df["actual"].to_numpy(dtype="float64"))
        common_mask = common_mask & pred_ok & act_ok

    common_count = int(common_mask.sum())
    common_rows: dict[str, dict[str, Any]] = {}
    for name, df in zip(names, frames):
        sub = df.loc[common_mask].copy()
        sub_metrics = compute_forecast_metrics(sub)
        common_rows[name] = {
            "common_subset_count": common_count,
            "common_subset_mae": sub_metrics["mae"],
            "common_subset_rmse": sub_metrics["rmse"],
            "common_subset_peak_hour_mae": sub_metrics["peak_hour_mae"],
        }

    out = comparison_df.copy()
    for col in (
        "common_subset_count",
        "common_subset_mae",
        "common_subset_rmse",
        "common_subset_peak_hour_mae",
    ):
        out[col] = [common_rows[m][col] for m in out["model"]]
    return out


def run_holt_winters_pipeline(
    config_path: str | Path = "configs/config.yaml",
) -> dict[str, Any]:
    """Run validation tuning, holdout test evaluation, and 3-model comparison."""
    config = load_config(config_path)
    paths_cfg = config.get("paths", {})
    data_cfg = config.get("data", {})
    split_cfg = config.get("split", {})
    hw_cfg = config.get("models", {}).get("holt_winters", {})

    processed_dir = Path(paths_cfg.get("processed_dir", "data/processed"))
    forecasts_dir = Path(paths_cfg.get("forecasts_dir", "artifacts/forecasts"))
    metrics_dir = Path(paths_cfg.get("metrics_dir", "artifacts/metrics"))

    timestamp_col = data_cfg.get("timestamp_col", "timestamp")
    target_col = data_cfg.get("target_col", "cnt")
    horizon_hours = int(split_cfg.get("horizon_hours", 24))

    history_window_days = hw_cfg.get("history_window_days", 42)
    min_history_hours = int(hw_cfg.get("min_history_hours", 336))
    min_non_missing = int(hw_cfg.get("min_non_missing_observations", 168))
    maxiter = int(hw_cfg.get("maxiter", 15))
    tuning_configs = hw_cfg.get("tuning_configs", list(DEFAULT_HW_TUNING_CONFIGS))

    train_df = pd.read_parquet(processed_dir / "train.parquet")
    val_df = pd.read_parquet(processed_dir / "validation.parquet")
    test_df = pd.read_parquet(processed_dir / "test.parquet")

    # 1. Validation-only tuning (test_df never passed)
    tuning_df, selected_cfg, selected_params, val_forecasts, val_metrics = (
        tune_holt_winters_on_validation(
            train_df=train_df,
            val_df=val_df,
            tuning_configs=tuning_configs,
            horizon_hours=horizon_hours,
            history_window_days=history_window_days,
            min_history_hours=min_history_hours,
            min_non_missing_observations=min_non_missing,
            maxiter=maxiter,
            timestamp_col=timestamp_col,
            target_col=target_col,
        )
    )

    # 2. Final holdout test rolling-origin evaluation with frozen validation-selected config
    full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    test_forecasts, test_metrics = evaluate_holt_winters_rolling_origin(
        history_pool_df=full_df,
        evaluation_df=test_df,
        trend=bool(selected_cfg["trend"]),
        damped_trend=bool(selected_cfg["damped_trend"]),
        seasonal=str(selected_cfg.get("seasonal", "add")),
        seasonal_periods=int(selected_cfg.get("seasonal_periods", 168)),
        horizon_hours=horizon_hours,
        history_window_days=history_window_days,
        min_history_hours=min_history_hours,
        min_non_missing_observations=min_non_missing,
        maxiter=maxiter,
        learned_params=selected_params,
        config_label=str(selected_cfg.get("name", "selected")),
        timestamp_col=timestamp_col,
        target_col=target_col,
    )
    test_metrics["split"] = "test"

    # 3. Compare Seasonal Naive, LightGBM, and Holt-Winters on identical timestamps
    sn_val_df = pd.read_parquet(forecasts_dir / "seasonal_naive_validation.parquet")
    sn_test_df = pd.read_parquet(forecasts_dir / "seasonal_naive_test.parquet")
    lgb_val_df = pd.read_parquet(forecasts_dir / "lightgbm_validation.parquet")
    lgb_test_df = pd.read_parquet(forecasts_dir / "lightgbm_test.parquet")

    sn_val_m = json.loads(
        (metrics_dir / "seasonal_naive_validation.json").read_text(encoding="utf-8")
    )
    sn_test_m = json.loads(
        (metrics_dir / "seasonal_naive_test.json").read_text(encoding="utf-8")
    )
    lgb_val_m = json.loads(
        (metrics_dir / "lightgbm_validation.json").read_text(encoding="utf-8")
    )
    lgb_test_m = json.loads(
        (metrics_dir / "lightgbm_test.json").read_text(encoding="utf-8")
    )

    comp_val = build_model_comparison_table(
        [
            ("seasonal_naive", sn_val_df, sn_val_m),
            ("lightgbm", lgb_val_df, lgb_val_m),
            ("holt_winters", val_forecasts, val_metrics),
        ]
    )
    comp_val = add_common_subset_metrics(
        comp_val,
        [
            ("seasonal_naive", sn_val_df),
            ("lightgbm", lgb_val_df),
            ("holt_winters", val_forecasts),
        ],
    )

    comp_test = build_model_comparison_table(
        [
            ("seasonal_naive", sn_test_df, sn_test_m),
            ("lightgbm", lgb_test_df, lgb_test_m),
            ("holt_winters", test_forecasts, test_metrics),
        ]
    )
    comp_test = add_common_subset_metrics(
        comp_test,
        [
            ("seasonal_naive", sn_test_df),
            ("lightgbm", lgb_test_df),
            ("holt_winters", test_forecasts),
        ],
    )

    # 4. Persist required artifacts
    forecasts_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    val_forecast_path = forecasts_dir / "holt_winters_validation.parquet"
    test_forecast_path = forecasts_dir / "holt_winters_test.parquet"
    val_metrics_path = metrics_dir / "holt_winters_validation.json"
    test_metrics_path = metrics_dir / "holt_winters_test.json"
    tuning_csv_path = metrics_dir / "holt_winters_tuning.csv"
    comp_val_path = metrics_dir / "model_comparison_validation.csv"
    comp_test_path = metrics_dir / "model_comparison_test.csv"

    val_forecasts.to_parquet(val_forecast_path, index=False)
    test_forecasts.to_parquet(test_forecast_path, index=False)
    save_metrics_json(val_metrics, val_metrics_path)
    save_metrics_json(test_metrics, test_metrics_path)
    tuning_df.to_csv(tuning_csv_path, index=False)
    comp_val.to_csv(comp_val_path, index=False)
    comp_test.to_csv(comp_test_path, index=False)

    return {
        "selected_config": selected_cfg,
        "selected_params": selected_params.tolist(),
        "tuning_results": tuning_df,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "comparison_validation": comp_val,
        "comparison_test": comp_test,
        "paths": {
            "validation_forecasts": str(val_forecast_path),
            "test_forecasts": str(test_forecast_path),
            "validation_metrics": str(val_metrics_path),
            "test_metrics": str(test_metrics_path),
            "tuning_csv": str(tuning_csv_path),
            "comparison_validation": str(comp_val_path),
            "comparison_test": str(comp_test_path),
        },
    }


if __name__ == "__main__":
    output = run_holt_winters_pipeline()
    print("Selected config:", output["selected_config"])
    print("\nHolt-Winters Tuning Results (Validation):")
    print(output["tuning_results"].to_string(index=False))
    print("\n3-Model Comparison (Validation):")
    print(output["comparison_validation"].to_string(index=False))
    print("\n3-Model Comparison (Final Holdout Test):")
    print(output["comparison_test"].to_string(index=False))
