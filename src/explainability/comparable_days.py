"""Origin-safe comparable historical day analysis for demand explanations."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_MIN_COMPARABLE_DAYS = 4
DEFAULT_LOOKBACK_DAYS = 120
DEFAULT_MAX_COMPARABLE_DAYS = 12


@dataclass(frozen=True)
class ComparableDayStats:
    """Comparable-day reference statistics computed strictly before forecast_origin."""

    forecast_date: str
    matching_tier: str
    matching_criteria: str
    comparable_day_count: int
    comparable_dates: list[str]
    reference_daily_total: float | None
    reference_daily_median: float | None
    hourly_reference_mean: dict[int, float]
    fallback_used: bool
    insufficient_history: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize statistics to a JSON-safe dictionary."""
        return asdict(self)


def compute_comparable_day_stats(
    history_df: pd.DataFrame,
    forecast_origin: pd.Timestamp | str,
    target_calendar_profile: dict[str, int],
    timestamp_col: str = "timestamp",
    target_col: str = "cnt",
    min_comparable_days: int = DEFAULT_MIN_COMPARABLE_DAYS,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    max_comparable_days: int = DEFAULT_MAX_COMPARABLE_DAYS,
) -> ComparableDayStats:
    """Find comparable historical days strictly prior to ``forecast_origin``.

    Only complete historical days (all 24 observed hours with non-null ``cnt``)
    strictly before ``forecast_origin`` are eligible so partial outage days do
    not bias the daily total downward.

    Matching hierarchy:
    1. ``exact_calendar_match``: same ``is_holiday``, ``is_weekend``, and ``season``
       within the trailing ``lookback_days`` calendar window.
    2. ``same_holiday_and_weekend``: same ``is_holiday`` and ``is_weekend`` across
       all prior history.
    3. ``same_weekend_status``: same ``is_weekend`` across all prior history.
    4. ``no_comparable_days``: no complete historical days available.
    """
    origin_ts = pd.Timestamp(forecast_origin)
    if origin_ts.hour != 0 or origin_ts.minute != 0 or origin_ts.second != 0:
        raise ValueError(f"forecast_origin must be midnight (00:00:00), got {origin_ts}")

    required = {timestamp_col, target_col}
    missing_cols = sorted(required - set(history_df.columns))
    if missing_cols:
        raise ValueError(f"history_df missing required columns: {missing_cols}")

    ts = pd.to_datetime(history_df[timestamp_col], errors="raise")
    strict_df = history_df.loc[ts < origin_ts].copy()

    forecast_date_str = origin_ts.strftime("%Y-%m-%d")
    if strict_df.empty:
        return ComparableDayStats(
            forecast_date=forecast_date_str,
            matching_tier="no_comparable_days",
            matching_criteria="No historical days available prior to forecast origin",
            comparable_day_count=0,
            comparable_dates=[],
            reference_daily_total=None,
            reference_daily_median=None,
            hourly_reference_mean={},
            fallback_used=True,
            insufficient_history=True,
        )

    strict_df["_ts"] = pd.to_datetime(strict_df[timestamp_col], errors="raise")
    strict_df["_date"] = strict_df["_ts"].dt.normalize()
    strict_df["_hour"] = strict_df["_ts"].dt.hour.astype(int)
    strict_df["_cnt"] = pd.to_numeric(strict_df[target_col], errors="coerce")
    strict_df = strict_df.loc[strict_df["_cnt"].notna()].copy()

    if strict_df.empty:
        return ComparableDayStats(
            forecast_date=forecast_date_str,
            matching_tier="no_comparable_days",
            matching_criteria="No valid historical demand values prior to forecast origin",
            comparable_day_count=0,
            comparable_dates=[],
            reference_daily_total=None,
            reference_daily_median=None,
            hourly_reference_mean={},
            fallback_used=True,
            insufficient_history=True,
        )

    # Compute day-level attributes strictly from prior history
    strict_df["_is_weekend"] = (strict_df["_ts"].dt.dayofweek >= 5).astype(int)
    if "holiday" in strict_df.columns:
        strict_df["_is_holiday"] = pd.to_numeric(strict_df["holiday"], errors="coerce").fillna(0).astype(int)
    else:
        strict_df["_is_holiday"] = 0
    if "season" in strict_df.columns:
        strict_df["_season"] = pd.to_numeric(strict_df["season"], errors="coerce").fillna(1).astype(int)
    else:
        strict_df["_season"] = 1

    day_agg = (
        strict_df.groupby("_date", sort=True)
        .agg(
            hour_count=("_hour", "nunique"),
            daily_total=("_cnt", "sum"),
            is_weekend=("_is_weekend", "first"),
            is_holiday=("_is_holiday", "first"),
            season=("_season", "first"),
        )
        .reset_index()
    )
    # Require complete 24-hour days so missing-hour days do not deflate daily totals
    complete_days = day_agg.loc[day_agg["hour_count"] == 24].copy()

    target_holiday = int(target_calendar_profile.get("is_holiday", 0))
    target_weekend = int(target_calendar_profile.get("is_weekend", int(origin_ts.dayofweek >= 5)))
    target_season = int(target_calendar_profile.get("season", 1))
    lookback_start = origin_ts.normalize() - timedelta(days=lookback_days)

    tier_1 = complete_days.loc[
        (complete_days["_date"] >= lookback_start)
        & (complete_days["is_holiday"] == target_holiday)
        & (complete_days["is_weekend"] == target_weekend)
        & (complete_days["season"] == target_season)
    ]
    tier_2 = complete_days.loc[
        (complete_days["is_holiday"] == target_holiday)
        & (complete_days["is_weekend"] == target_weekend)
    ]
    tier_3 = complete_days.loc[complete_days["is_weekend"] == target_weekend]

    if len(tier_1) >= min_comparable_days:
        matched = tier_1.tail(max_comparable_days)
        tier_name = "exact_calendar_match"
        criteria = (
            f"Complete historical days within prior {lookback_days} days matching "
            f"holiday={target_holiday}, weekend={target_weekend}, season={target_season}"
        )
        fallback_used = False
        insufficient = False
    elif len(tier_2) >= min_comparable_days:
        matched = tier_2.tail(max_comparable_days)
        tier_name = "same_holiday_and_weekend"
        criteria = (
            f"Fallback across all prior history matching holiday={target_holiday} "
            f"and weekend={target_weekend}"
        )
        fallback_used = True
        insufficient = False
    elif len(tier_3) > 0:
        matched = tier_3.tail(max_comparable_days)
        tier_name = "same_weekend_status"
        criteria = (
            f"Fallback across all prior history matching weekend={target_weekend} "
            f"(fewer than {min_comparable_days} exact holiday/season matches)"
        )
        fallback_used = True
        insufficient = len(matched) < min_comparable_days
    elif len(complete_days) > 0:
        matched = complete_days.tail(max_comparable_days)
        tier_name = "all_prior_complete_days"
        criteria = "Fallback across all complete prior historical days"
        fallback_used = True
        insufficient = len(matched) < min_comparable_days
    else:
        return ComparableDayStats(
            forecast_date=forecast_date_str,
            matching_tier="no_comparable_days",
            matching_criteria="No complete 24-hour historical days available prior to origin",
            comparable_day_count=0,
            comparable_dates=[],
            reference_daily_total=None,
            reference_daily_median=None,
            hourly_reference_mean={},
            fallback_used=True,
            insufficient_history=True,
        )

    matched_dates = set(matched["_date"].tolist())
    matched_hours = strict_df.loc[strict_df["_date"].isin(matched_dates)]
    hourly_means = (
        matched_hours.groupby("_hour")["_cnt"]
        .mean()
        .to_dict()
    )

    return ComparableDayStats(
        forecast_date=forecast_date_str,
        matching_tier=tier_name,
        matching_criteria=criteria,
        comparable_day_count=int(len(matched)),
        comparable_dates=[d.strftime("%Y-%m-%d") for d in matched["_date"]],
        reference_daily_total=round(float(matched["daily_total"].mean()), 2),
        reference_daily_median=round(float(matched["daily_total"].median()), 2),
        hourly_reference_mean={int(k): round(float(v), 2) for k, v in hourly_means.items()},
        fallback_used=fallback_used,
        insufficient_history=insufficient,
    )
