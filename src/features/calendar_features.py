"""Forecast-time calendar feature generation."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

CALENDAR_FEATURE_COLUMNS: tuple[str, ...] = (
    "hour",
    "day_of_week",
    "day_of_month",
    "month",
    "is_weekend",
    "is_holiday",
    "is_workingday",
    "season",
)


def extract_calendar_reference(
    df: pd.DataFrame,
    timestamp_col: str = "timestamp",
) -> pd.DataFrame:
    """Extract day-level deterministic calendar attributes from dataset rows.

    Only known calendar metadata (``holiday``, ``workingday``, ``season``) is
    retained. Target and weather columns are never included.
    """
    if timestamp_col not in df.columns:
        raise ValueError(f"Column '{timestamp_col}' is required to build calendar reference.")

    ts = pd.to_datetime(df[timestamp_col], errors="raise")
    ref = pd.DataFrame({"date": ts.dt.normalize()})

    for col in ("holiday", "workingday", "season"):
        if col in df.columns:
            ref[col] = pd.to_numeric(df[col], errors="raise")

    ref = ref.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    return ref


def _infer_uci_season(timestamps: pd.DatetimeIndex) -> np.ndarray:
    """Infer UCI Bike Sharing season (1..4) from calendar month/day cutoffs.

    Used only when a date is absent from ``calendar_reference``:
    - 1: Dec 21 - Mar 20
    - 2: Mar 21 - Jun 20
    - 3: Jun 21 - Sep 22
    - 4: Sep 23 - Dec 20
    """
    mmdd = timestamps.month * 100 + timestamps.day
    season = np.ones(len(timestamps), dtype="int8")
    season[(mmdd >= 321) & (mmdd <= 620)] = 2
    season[(mmdd >= 621) & (mmdd <= 922)] = 3
    season[(mmdd >= 923) & (mmdd <= 1220)] = 4
    return season


def generate_calendar_features(
    target_timestamps: Iterable[pd.Timestamp] | pd.DatetimeIndex,
    calendar_reference: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Generate calendar features known at forecast time for ``target_timestamps``.

    Feature encodings:
    - ``hour``: integer hour of day ``0..23`` from ``target_timestamp``.
    - ``day_of_week``: integer day of week ``0=Monday..6=Sunday`` (pandas convention).
    - ``day_of_month``: integer day of month ``1..31``.
    - ``month``: integer month ``1..12``.
    - ``is_weekend``: ``1`` if Saturday/Sunday (``day_of_week >= 5``), else ``0``.
    - ``is_holiday``: ``1`` if dataset marks the date as a holiday, else ``0``
      (never invents external holidays if date is not in ``calendar_reference``).
    - ``is_workingday``: ``1`` if neither weekend nor holiday, else ``0``.
    - ``season``: UCI Bike Sharing season code ``1..4``.
    """
    ts_index = pd.DatetimeIndex(pd.to_datetime(list(target_timestamps), errors="raise"))
    if ts_index.isna().any():
        raise ValueError("target_timestamps cannot contain NaT values.")

    day_of_week = ts_index.dayofweek.astype("int32")
    is_weekend = (day_of_week >= 5).astype("int8")

    out = pd.DataFrame(
        {
            "target_timestamp": ts_index,
            "hour": ts_index.hour.astype("int32"),
            "day_of_week": day_of_week,
            "day_of_month": ts_index.day.astype("int32"),
            "month": ts_index.month.astype("int32"),
            "is_weekend": is_weekend,
        }
    )

    target_dates = pd.Series(ts_index.normalize(), index=out.index, name="date")

    if calendar_reference is not None and not calendar_reference.empty:
        ref = calendar_reference.copy()
        ref["date"] = pd.to_datetime(ref["date"]).dt.normalize()
        ref = ref.drop_duplicates(subset=["date"]).set_index("date")

        if "holiday" in ref.columns:
            holiday_vals = target_dates.map(ref["holiday"]).fillna(0).astype("int8")
        else:
            holiday_vals = pd.Series(0, index=out.index, dtype="int8")

        if "workingday" in ref.columns:
            default_workingday = ((is_weekend == 0) & (holiday_vals == 0)).astype("int8")
            workingday_vals = (
                target_dates.map(ref["workingday"])
                .fillna(pd.Series(default_workingday, index=out.index))
                .astype("int8")
            )
        else:
            workingday_vals = ((is_weekend == 0) & (holiday_vals == 0)).astype("int8")

        if "season" in ref.columns:
            fallback_season = pd.Series(_infer_uci_season(ts_index), index=out.index)
            season_vals = (
                target_dates.map(ref["season"]).fillna(fallback_season).astype("int8")
            )
        else:
            season_vals = pd.Series(_infer_uci_season(ts_index), index=out.index, dtype="int8")
    else:
        holiday_vals = pd.Series(0, index=out.index, dtype="int8")
        workingday_vals = pd.Series(
            ((is_weekend == 0) & (holiday_vals == 0)).astype("int8"),
            index=out.index,
            dtype="int8",
        )
        season_vals = pd.Series(_infer_uci_season(ts_index), index=out.index, dtype="int8")

    out["is_holiday"] = holiday_vals.to_numpy()
    out["is_workingday"] = workingday_vals.to_numpy()
    out["season"] = season_vals.to_numpy()

    return out
