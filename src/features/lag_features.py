"""Origin-aware historical demand lag and rolling feature engineering."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Iterable

import numpy as np
import pandas as pd

LAG_FEATURE_COLUMNS: tuple[str, ...] = (
    "lag_24",
    "lag_48",
    "lag_168",
    "rolling_mean_7d_same_hour",
    "rolling_mean_28d_same_hour",
    "rolling_std_7d_same_hour",
)

DEFAULT_MIN_PERIODS_7D_MEAN = 3
DEFAULT_MIN_PERIODS_28D_MEAN = 7
DEFAULT_MIN_PERIODS_7D_STD = 2


@dataclass(frozen=True)
class IndexedTargetHistory:
    """Read-only timestamp-indexed target series preserving missing hours as gaps."""

    series: pd.Series

    @property
    def timestamps(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.series.index)


def build_target_history_index(
    history_df: pd.DataFrame,
    timestamp_col: str = "timestamp",
    target_col: str = "cnt",
) -> IndexedTargetHistory:
    """Index historical ``cnt`` by ``timestamp`` without zero-filling missing hours."""
    if timestamp_col not in history_df.columns or target_col not in history_df.columns:
        raise ValueError(
            f"History DataFrame must contain '{timestamp_col}' and '{target_col}'."
        )

    ts = pd.to_datetime(history_df[timestamp_col], errors="raise")
    if ts.isna().any():
        raise ValueError(f"History '{timestamp_col}' cannot contain NaT values.")
    if ts.duplicated().any():
        raise ValueError(f"History '{timestamp_col}' must contain unique timestamps.")

    series = pd.Series(
        pd.to_numeric(history_df[target_col], errors="raise").to_numpy(dtype="float64"),
        index=pd.DatetimeIndex(ts),
        name=target_col,
    ).sort_index()
    return IndexedTargetHistory(series=series)


def _lookup_strictly_before_origin(
    history_series: pd.Series,
    lookup_timestamps: pd.DatetimeIndex,
    origin_ts: pd.Timestamp,
) -> np.ndarray:
    """Fetch values at ``lookup_timestamps`` strictly prior to ``origin_ts``.

    Any timestamp >= ``origin_ts`` or absent from ``history_series`` returns ``np.nan``.
    """
    valid_mask = lookup_timestamps < origin_ts
    result = np.full(len(lookup_timestamps), np.nan, dtype="float64")
    if not valid_mask.any() or history_series.empty:
        return result

    candidate_ts = lookup_timestamps[valid_mask]
    matched = history_series.reindex(candidate_ts).to_numpy(dtype="float64")
    result[valid_mask] = matched
    return result


def compute_historical_demand_features(
    history: pd.DataFrame | IndexedTargetHistory,
    forecast_origin: pd.Timestamp | str,
    target_timestamps: Iterable[pd.Timestamp] | pd.DatetimeIndex,
    timestamp_col: str = "timestamp",
    target_col: str = "cnt",
    min_periods_7d_mean: int = DEFAULT_MIN_PERIODS_7D_MEAN,
    min_periods_28d_mean: int = DEFAULT_MIN_PERIODS_28D_MEAN,
    min_periods_7d_std: int = DEFAULT_MIN_PERIODS_7D_STD,
    return_source_timestamps: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, list[pd.Timestamp]]:
    """Compute origin-aware lag and same-hour rolling features strictly before origin.

    All source observations must satisfy ``source_timestamp < forecast_origin``.
    Missing historical timestamps remain ``NaN`` and are never imputed as ``0``.
    """
    origin_ts = pd.Timestamp(forecast_origin)
    if min_periods_7d_mean < 1 or min_periods_28d_mean < 1:
        raise ValueError("min_periods for rolling means must be >= 1.")
    if min_periods_7d_std < 2:
        raise ValueError("min_periods_7d_std must be >= 2 for ddof=1 standard deviation.")
    target_index = pd.DatetimeIndex(pd.to_datetime(list(target_timestamps), errors="raise"))

    if len(target_index) == 0:
        raise ValueError("target_timestamps cannot be empty.")
    if (target_index < origin_ts).any():
        raise ValueError("All target_timestamps must be >= forecast_origin.")

    indexed = (
        history
        if isinstance(history, IndexedTargetHistory)
        else build_target_history_index(
            history, timestamp_col=timestamp_col, target_col=target_col
        )
    )

    # Strictly isolate observations prior to the forecast origin.
    strict_history = indexed.series.loc[indexed.series.index < origin_ts]

    lag_24_ts = pd.DatetimeIndex([ts - timedelta(hours=24) for ts in target_index])
    lag_48_ts = pd.DatetimeIndex([ts - timedelta(hours=48) for ts in target_index])
    lag_168_ts = pd.DatetimeIndex([ts - timedelta(hours=168) for ts in target_index])

    lag_24 = _lookup_strictly_before_origin(strict_history, lag_24_ts, origin_ts)
    lag_48 = _lookup_strictly_before_origin(strict_history, lag_48_ts, origin_ts)
    lag_168 = _lookup_strictly_before_origin(strict_history, lag_168_ts, origin_ts)

    # Build (n_targets x 28) matrix of same-hour historical observations from D-1..D-28
    # Every offset k >= 1 day maps D hh:00 to (D - k) hh:00, which is strictly < D 00:00.
    n_targets = len(target_index)
    window_28 = np.full((n_targets, 28), np.nan, dtype="float64")
    consulted_timestamps: set[pd.Timestamp] = set()

    for day_offset in range(1, 29):
        shifted_ts = pd.DatetimeIndex(
            [ts - timedelta(days=day_offset) for ts in target_index]
        )
        vals = _lookup_strictly_before_origin(strict_history, shifted_ts, origin_ts)
        window_28[:, day_offset - 1] = vals
        if return_source_timestamps:
            present_mask = ~np.isnan(vals)
            for ts_val in shifted_ts[present_mask]:
                consulted_timestamps.add(pd.Timestamp(ts_val))

    window_7 = window_28[:, :7]

    count_7 = np.sum(~np.isnan(window_7), axis=1)
    count_28 = np.sum(~np.isnan(window_28), axis=1)

    rolling_mean_7d = np.full(n_targets, np.nan, dtype="float64")
    mask_7d_mean = count_7 >= min_periods_7d_mean
    if mask_7d_mean.any():
        rolling_mean_7d[mask_7d_mean] = np.nanmean(window_7[mask_7d_mean], axis=1)

    rolling_mean_28d = np.full(n_targets, np.nan, dtype="float64")
    mask_28d_mean = count_28 >= min_periods_28d_mean
    if mask_28d_mean.any():
        rolling_mean_28d[mask_28d_mean] = np.nanmean(window_28[mask_28d_mean], axis=1)

    rolling_std_7d = np.full(n_targets, np.nan, dtype="float64")
    mask_7d_std = count_7 >= min_periods_7d_std
    if mask_7d_std.any():
        rolling_std_7d[mask_7d_std] = np.nanstd(
            window_7[mask_7d_std], axis=1, ddof=1
        )

    features = pd.DataFrame(
        {
            "target_timestamp": target_index,
            "lag_24": lag_24,
            "lag_48": lag_48,
            "lag_168": lag_168,
            "rolling_mean_7d_same_hour": rolling_mean_7d,
            "rolling_mean_28d_same_hour": rolling_mean_28d,
            "rolling_std_7d_same_hour": rolling_std_7d,
        }
    )

    if return_source_timestamps:
        return features, sorted(consulted_timestamps)
    return features
