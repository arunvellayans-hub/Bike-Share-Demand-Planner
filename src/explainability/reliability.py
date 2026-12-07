"""Forecast-time reliability and uncertainty flagging (non-interval warnings)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import timedelta
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src.explainability.comparable_days import ComparableDayStats


@dataclass(frozen=True)
class ReliabilityAssessment:
    """Operator-facing reliability status and explicit warning reasons."""

    status: str  # "Normal reliability" or "Less reliable"
    reasons: list[str]
    flags: list[str]
    is_calibrated_interval: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize assessment to dictionary."""
        return asdict(self)


def assess_forecast_reliability(
    model_name: str,
    forecast_origin: pd.Timestamp | str,
    target_calendar_profile: Mapping[str, int],
    comparable_stats: ComparableDayStats,
    predictions_df: pd.DataFrame,
    history_df: pd.DataFrame,
    feature_frame: pd.DataFrame | None = None,
    model_fit_succeeded: bool = True,
    model_failure_reason: str | None = None,
    timestamp_col: str = "timestamp",
    target_col: str = "cnt",
) -> ReliabilityAssessment:
    """Assess forecast reliability strictly from forecast-time inputs prior to origin.

    Produces warning labels (``"Normal reliability"`` or ``"Less reliable"``)
    with explicit reasons; these are qualitative operational warnings rather than
    calibrated statistical prediction intervals.
    """
    origin_ts = pd.Timestamp(forecast_origin)
    flags: list[str] = []
    reasons: list[str] = []

    if not model_fit_succeeded:
        flags.append("model_fit_unavailable")
        reasons.append(
            f"Forecast model could not fit on available history ({model_failure_reason or 'insufficient data'})."
        )

    # 1. Public holiday check
    if int(target_calendar_profile.get("is_holiday", 0)) == 1:
        flags.append("holiday")
        reasons.append(
            "Target date is a public holiday, which historically produces irregular ridership patterns."
        )

    # 2. Comparable-day sample sufficiency / rare calendar profile
    if comparable_stats.insufficient_history or comparable_stats.comparable_day_count == 0:
        flags.append("insufficient_comparable_days")
        reasons.append(
            f"Only {comparable_stats.comparable_day_count} complete comparable historical day(s) available prior to forecast time."
        )
    elif comparable_stats.fallback_used:
        flags.append("rare_calendar_combination")
        reasons.append(
            f"Used broadened historical comparison ({comparable_stats.comparable_day_count} days) due to limited exact seasonal/holiday matches."
        )

    # 3. Unavailable predictions (e.g., Seasonal Naive missing t - 168h)
    unavailable_count = int((~predictions_df["prediction_available"].astype(bool)).sum())
    if unavailable_count > 0:
        flags.append("unavailable_predictions")
        reasons.append(
            f"{unavailable_count} of 24 forecast hours have unavailable predictions due to missing prior observations."
        )

    # 4. Missing historical feature values (e.g., LightGBM NaN lags from prior outage)
    if feature_frame is not None:
        historical_cols = [
            c
            for c in feature_frame.columns
            if c.startswith("lag_") or c.startswith("rolling_")
        ]
        if historical_cols:
            missing_feat_cells = int(feature_frame[historical_cols].isna().sum().sum())
            if missing_feat_cells > 0:
                flags.append("missing_historical_features")
                reasons.append(
                    f"{missing_feat_cells} historical demand feature cell(s) are missing due to prior data gaps; model fallback handling was used."
                )

    # 5. Recent 7-day outage strictly before forecast_origin
    ts = pd.to_datetime(history_df[timestamp_col], errors="raise")
    week_start = origin_ts - timedelta(days=7)
    recent_hist = history_df.loc[(ts >= week_start) & (ts < origin_ts)]
    recent_observed_hours = int(
        pd.to_numeric(recent_hist[target_col], errors="coerce").notna().sum()
    )
    expected_recent_hours = 7 * 24
    missing_recent_hours = expected_recent_hours - recent_observed_hours
    if missing_recent_hours >= 6:
        flags.append("recent_outage_in_history")
        reasons.append(
            f"{missing_recent_hours} hourly observations are missing in the preceding 7 days prior to midnight."
        )

    # 6. Model-specific limitation: negative raw overnight forecasts
    preds = pd.to_numeric(predictions_df["prediction"], errors="coerce")
    neg_count = int((preds < 0).sum())
    if neg_count > 0:
        model_label = {
            "lightgbm": "LightGBM",
            "holt_winters": "Holt-Winters",
            "seasonal_naive": "Seasonal Naive",
        }.get(model_name, model_name)
        flags.append("negative_raw_prediction")
        reasons.append(
            f"{model_label} produced {neg_count} negative overnight raw prediction(s) from its unconstrained output; those hours are floored to 0 rentals for display."
        )

    # 7. High recent 7-day demand volatility relative to level
    if feature_frame is not None and {
        "rolling_mean_7d_same_hour",
        "rolling_std_7d_same_hour",
    }.issubset(feature_frame.columns):
        daytime = feature_frame.loc[
            feature_frame["rolling_mean_7d_same_hour"] >= 50.0
        ]
        if not daytime.empty:
            cv = (
                daytime["rolling_std_7d_same_hour"] / daytime["rolling_mean_7d_same_hour"]
            ).dropna()
            if not cv.empty and float(cv.median()) >= 0.45:
                flags.append("high_recent_volatility")
                reasons.append(
                    "Recent 7-day demand variability across comparable hours is elevated (median coefficient of variation >= 45%)."
                )

    status = "Less reliable" if flags else "Normal reliability"
    if not reasons:
        reasons.append(
            "Complete recent weekly history and sufficient comparable historical days support normal forecast reliability."
        )

    return ReliabilityAssessment(
        status=status,
        reasons=reasons,
        flags=flags,
        is_calibrated_interval=False,
    )
