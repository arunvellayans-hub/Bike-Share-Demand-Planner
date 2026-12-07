"""Model-faithful explanation adapters for LightGBM, Seasonal Naive, and Holt-Winters."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import timedelta
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.features.feature_pipeline import generate_features_for_origin
from src.models.holt_winters import HoltWintersForecaster
from src.models.lightgbm_model import LightGBMForecaster
from src.models.seasonal_naive import SeasonalNaiveForecaster

# Technical predictor keys -> operator-friendly domain descriptions.
# Never expose raw technical keys like lag_168, hum, or temp in operator text.
FEATURE_DISPLAY_MAP: dict[str, str] = {
    "hour": "time of day",
    "day_of_week": "day-of-week schedule",
    "day_of_month": "time within the month",
    "month": "time of year",
    "is_weekend": "weekend vs. weekday pattern",
    "is_holiday": "public holiday status",
    "is_workingday": "workday vs. non-workday schedule",
    "season": "seasonal period",
    "lag_24": "yesterday's ridership at the same hour",
    "lag_48": "ridership two days earlier at the same hour",
    "lag_168": "last week's ridership at the same hour",
    "rolling_mean_7d_same_hour": "recent 7-day average ridership at this hour",
    "rolling_mean_28d_same_hour": "recent 28-day baseline ridership at this hour",
    "rolling_std_7d_same_hour": "recent 7-day demand variability at this hour",
}

CALENDAR_FACTOR_NAMES = {
    "hour",
    "day_of_week",
    "day_of_month",
    "month",
    "is_weekend",
    "is_holiday",
    "is_workingday",
    "season",
}


@dataclass(frozen=True)
class FactorContribution:
    """Single model-faithful driver fact traceable to an internal source or component."""

    internal_key: str
    display_label: str
    effect_value: float
    direction: str  # "positive", "negative", or "neutral"
    source_reference: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _direction_from_value(val: float, tol: float = 1e-6) -> str:
    if val > tol:
        return "positive"
    if val < -tol:
        return "negative"
    return "neutral"


class LightGBMExplanationAdapter:
    """Adapter extracting native TreeSHAP contributions (pred_contrib=True) from LightGBM."""

    def __init__(self, model: LightGBMForecaster) -> None:
        self.model = model

    def explain_origin(
        self,
        history_df: pd.DataFrame,
        forecast_origin: pd.Timestamp | str,
        calendar_reference: pd.DataFrame | None = None,
        reconciliation_atol: float = 1e-3,
    ) -> dict[str, Any]:
        origin_ts = pd.Timestamp(forecast_origin)
        features_df = generate_features_for_origin(
            history_df=history_df,
            forecast_origin=origin_ts,
            calendar_reference=calendar_reference,
        )
        preds_df = self.model.predict_from_features(features_df)
        contribs = self.model.predict_contributions(features_df)

        feature_cols = list(self.model.feature_names_in_)
        if contribs.shape != (len(features_df), len(feature_cols) + 1):
            raise ValueError(
                f"Unexpected contribution matrix shape {contribs.shape} for {len(feature_cols)} features."
            )

        raw_preds = preds_df["prediction"].to_numpy(dtype="float64")
        contrib_sums = contribs.sum(axis=1)
        diffs = np.abs(contrib_sums - raw_preds)
        max_diff = float(np.max(diffs))
        if not np.allclose(contrib_sums, raw_preds, rtol=1e-4, atol=reconciliation_atol):
            raise ValueError(
                f"LightGBM contribution reconciliation failed: max diff {max_diff:.6f}"
            )

        feat_contribs = contribs[:, : len(feature_cols)]
        bias_terms = contribs[:, len(feature_cols)]

        # Aggregate daily contributions across all 24 forecast hours
        daily_feat_totals = feat_contribs.sum(axis=0)
        daily_bias = float(bias_terms.sum())
        daily_pred_total = float(raw_preds.sum())

        daily_factors = self._rank_factors(feature_cols, daily_feat_totals)
        hourly_factors: dict[int, dict[str, Any]] = {}
        for idx, row_feat in features_df.iterrows():
            hr = int(row_feat["target_hour"])
            hr_vec = feat_contribs[idx]
            hourly_factors[hr] = {
                "hour": hr,
                "target_timestamp": pd.Timestamp(row_feat["target_timestamp"]).strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "predicted_value": round(float(raw_preds[idx]), 2),
                "bias_term": round(float(bias_terms[idx]), 2),
                "top_factors": [f.to_dict() for f in self._rank_factors(feature_cols, hr_vec)],
                "feature_values": {
                    col: (None if pd.isna(row_feat[col]) else float(row_feat[col]))
                    for col in feature_cols
                },
            }

        return {
            "model_identifier": "lightgbm",
            "model_version": self.model.config_label or "lightgbm",
            "predictions_df": preds_df,
            "feature_frame": features_df,
            "daily_predicted_total": round(daily_pred_total, 2),
            "daily_bias_term": round(daily_bias, 2),
            "daily_factors": [f.to_dict() for f in daily_factors],
            "hourly_factors": hourly_factors,
            "reconciliation": {
                "method": "lightgbm_pred_contrib",
                "bias_included": True,
                "max_abs_difference": round(max_diff, 8),
                "reconciled": True,
            },
            "model_limitations": [
                "Predictions are point estimates without weather forecasts; unconstrained regression outputs may occasionally be slightly negative at ultra-low overnight hours."
            ],
        }

    @staticmethod
    def _rank_factors(
        feature_cols: Sequence[str], values: np.ndarray
    ) -> list[FactorContribution]:
        order = np.argsort(-np.abs(values))
        factors: list[FactorContribution] = []
        for idx in order:
            col = feature_cols[int(idx)]
            val = float(values[int(idx)])
            factors.append(
                FactorContribution(
                    internal_key=col,
                    display_label=FEATURE_DISPLAY_MAP.get(col, "historical demand pattern"),
                    effect_value=round(val, 2),
                    direction=_direction_from_value(val),
                    source_reference=f"lightgbm_pred_contrib:{col}",
                )
            )
        return factors


class SeasonalNaiveExplanationAdapter:
    """Adapter explaining Seasonal Naive forecasts via exact t - 168h observations."""

    def __init__(self, model: SeasonalNaiveForecaster) -> None:
        self.model = model

    def explain_origin(
        self,
        history_df: pd.DataFrame,
        forecast_origin: pd.Timestamp | str,
        calendar_reference: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        _ = calendar_reference
        origin_ts = pd.Timestamp(forecast_origin)
        strict_hist = history_df.loc[
            pd.to_datetime(history_df["timestamp"]) < origin_ts
        ].copy()
        fitted = SeasonalNaiveForecaster(
            season_length_hours=self.model.season_length_hours,
            horizon_hours=self.model.horizon_hours,
        ).fit(strict_hist)
        preds_df = fitted.predict(origin_ts)

        avail_mask = preds_df["prediction_available"].to_numpy(dtype=bool)
        avail_count = int(avail_mask.sum())
        missing_count = int((~avail_mask).sum())
        daily_total = (
            round(float(preds_df.loc[avail_mask, "prediction"].sum()), 2)
            if avail_count > 0
            else None
        )

        source_dates = sorted(
            {
                pd.Timestamp(ts).strftime("%Y-%m-%d")
                for ts in preds_df["prediction_source_timestamp"]
            }
        )

        hourly_factors: dict[int, dict[str, Any]] = {}
        for _, row in preds_df.iterrows():
            hr = int(pd.Timestamp(row["target_timestamp"]).hour)
            src_ts = pd.Timestamp(row["prediction_source_timestamp"])
            is_avail = bool(row["prediction_available"])
            pred_val = float(row["prediction"]) if is_avail else None
            hourly_factors[hr] = {
                "hour": hr,
                "target_timestamp": pd.Timestamp(row["target_timestamp"]).strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "predicted_value": round(pred_val, 2) if pred_val is not None else None,
                "prediction_available": is_avail,
                "source_timestamp": src_ts.strftime("%Y-%m-%d %H:%M:%S"),
                "top_factors": [
                    FactorContribution(
                        internal_key="seasonal_naive_lag_168",
                        display_label=(
                            f"observed ridership from the same hour 7 days earlier ({src_ts.strftime('%Y-%m-%d %H:%M')})"
                            if is_avail
                            else f"unavailable historical observation from 7 days earlier ({src_ts.strftime('%Y-%m-%d %H:%M')})"
                        ),
                        effect_value=round(pred_val, 2) if pred_val is not None else 0.0,
                        direction="positive" if is_avail else "neutral",
                        source_reference=f"seasonal_naive:{src_ts.strftime('%Y-%m-%d %H:%M:%S')}",
                    ).to_dict()
                ],
            }

        daily_factors = [
            FactorContribution(
                internal_key="seasonal_naive_reference_week",
                display_label=(
                    f"direct copy of hourly ridership from 7 days earlier ({', '.join(source_dates)})"
                ),
                effect_value=daily_total if daily_total is not None else 0.0,
                direction="positive" if daily_total is not None else "neutral",
                source_reference=f"seasonal_naive_period:{self.model.season_length_hours}h",
            ).to_dict()
        ]

        return {
            "model_identifier": "seasonal_naive",
            "model_version": f"period_{self.model.season_length_hours}h",
            "predictions_df": preds_df,
            "feature_frame": None,
            "daily_predicted_total": daily_total,
            "available_hours_count": avail_count,
            "missing_hours_count": missing_count,
            "source_dates": source_dates,
            "daily_factors": daily_factors,
            "hourly_factors": hourly_factors,
            "reconciliation": {
                "method": "exact_168h_lookup",
                "reconciled": True,
            },
            "model_limitations": [
                "Copies demand directly from one week earlier; cannot adapt to holidays, recent trend shifts, or missing observations 168 hours prior."
            ],
        }


class HoltWintersExplanationAdapter:
    """Adapter extracting exact state-space level, trend, and seasonal components."""

    def __init__(
        self,
        trend: bool = True,
        damped_trend: bool = False,
        seasonal_periods: int = 168,
        history_window_days: int | None = 42,
        learned_params: Sequence[float] | np.ndarray | None = None,
        config_label: str = "Config A",
    ) -> None:
        self.trend = bool(trend)
        self.damped_trend = bool(damped_trend)
        self.seasonal_periods = int(seasonal_periods)
        self.history_window_days = history_window_days
        self.learned_params = (
            np.asarray(learned_params, dtype="float64")
            if learned_params is not None
            else None
        )
        self.config_label = config_label

    def explain_origin(
        self,
        history_df: pd.DataFrame,
        forecast_origin: pd.Timestamp | str,
        calendar_reference: pd.DataFrame | None = None,
        reconciliation_atol: float = 1e-2,
    ) -> dict[str, Any]:
        _ = calendar_reference
        origin_ts = pd.Timestamp(forecast_origin)
        strict_hist = history_df.loc[
            pd.to_datetime(history_df["timestamp"]) < origin_ts
        ].copy()

        hw = HoltWintersForecaster(
            trend=self.trend,
            damped_trend=self.damped_trend,
            seasonal="add",
            seasonal_periods=self.seasonal_periods,
            history_window_days=self.history_window_days,
            config_label=self.config_label,
        ).fit(
            strict_hist,
            cutoff_origin=origin_ts,
            fixed_params=self.learned_params,
        )
        preds_df = hw.predict(origin_ts)

        if not hw.fit_succeeded_ or hw.results_ is None:
            return {
                "model_identifier": "holt_winters",
                "model_version": self.config_label,
                "predictions_df": preds_df,
                "feature_frame": None,
                "fit_succeeded": False,
                "failure_reason": hw.failure_reason_,
                "daily_predicted_total": None,
                "daily_factors": [],
                "hourly_factors": {},
                "reconciliation": {"method": "state_space_decomposition", "reconciled": False},
                "model_limitations": [
                    f"Holt-Winters could not fit on available history: {hw.failure_reason_}"
                ],
            }

        filtered_last = hw.results_.states.filtered.iloc[-1]
        level_t = float(filtered_last["level"])
        trend_t = float(filtered_last["trend"]) if self.trend else 0.0

        phi = 1.0
        if self.trend and self.damped_trend:
            param_map = dict(zip(hw.learned_param_names_, hw.learned_params_))
            phi = float(param_map.get("damping_trend", 1.0))

        raw_preds = preds_df["prediction"].to_numpy(dtype="float64")
        hourly_factors: dict[int, dict[str, Any]] = {}
        daily_level_sum = 0.0
        daily_trend_sum = 0.0
        daily_seasonal_sum = 0.0
        max_diff = 0.0

        for h in range(1, 25):
            hr = h - 1
            if self.trend:
                if self.damped_trend:
                    cum_phi = float(sum(phi ** j for j in range(1, h + 1)))
                    trend_contrib = trend_t * cum_phi
                else:
                    trend_contrib = trend_t * h
            else:
                trend_contrib = 0.0

            lag_idx = self.seasonal_periods - h
            s_col = "seasonal" if lag_idx == 0 else f"seasonal.L{lag_idx}"
            seas_contrib = float(filtered_last[s_col])

            reconstructed = level_t + trend_contrib + seas_contrib
            diff = abs(reconstructed - float(raw_preds[hr]))
            if diff > max_diff:
                max_diff = diff

            daily_level_sum += level_t
            daily_trend_sum += trend_contrib
            daily_seasonal_sum += seas_contrib

            factors = [
                FactorContribution(
                    internal_key="hw_level",
                    display_label="estimated baseline demand level",
                    effect_value=round(level_t, 2),
                    direction=_direction_from_value(level_t),
                    source_reference="statespace:level",
                ).to_dict(),
                FactorContribution(
                    internal_key="hw_seasonal",
                    display_label="weekly-and-hourly seasonal cycle adjustment",
                    effect_value=round(seas_contrib, 2),
                    direction=_direction_from_value(seas_contrib),
                    source_reference=f"statespace:{s_col}",
                ).to_dict(),
            ]
            if self.trend:
                trend_label = (
                    "damped short-term demand trend"
                    if self.damped_trend
                    else "recent additive demand trend"
                )
                factors.append(
                    FactorContribution(
                        internal_key="hw_trend",
                        display_label=trend_label,
                        effect_value=round(trend_contrib, 2),
                        direction=_direction_from_value(trend_contrib),
                        source_reference="statespace:trend",
                    ).to_dict()
                )

            # Sort drivers after baseline level by absolute adjustment magnitude
            hourly_factors[hr] = {
                "hour": hr,
                "target_timestamp": pd.Timestamp(
                    preds_df.iloc[hr]["target_timestamp"]
                ).strftime("%Y-%m-%d %H:%M:%S"),
                "predicted_value": round(float(raw_preds[hr]), 2),
                "level_component": round(level_t, 2),
                "trend_component": round(trend_contrib, 2) if self.trend else None,
                "seasonal_component": round(seas_contrib, 2),
                "damping_factor": round(phi, 4) if self.damped_trend else None,
                "top_factors": factors,
            }

        if max_diff > reconciliation_atol:
            raise ValueError(
                f"Holt-Winters component decomposition diff {max_diff:.6f} exceeded tolerance {reconciliation_atol}"
            )

        daily_factors = [
            FactorContribution(
                internal_key="hw_daily_level",
                display_label="recent baseline ridership level across 24 hours",
                effect_value=round(daily_level_sum, 2),
                direction=_direction_from_value(daily_level_sum),
                source_reference="statespace:24x_level",
            ).to_dict(),
            FactorContribution(
                internal_key="hw_daily_seasonal",
                display_label="net weekly seasonal adjustment for this day of the week",
                effect_value=round(daily_seasonal_sum, 2),
                direction=_direction_from_value(daily_seasonal_sum),
                source_reference="statespace:sum_24h_seasonal",
            ).to_dict(),
        ]
        if self.trend:
            daily_factors.append(
                FactorContribution(
                    internal_key="hw_daily_trend",
                    display_label=(
                        "damped trend drift over the 24-hour horizon"
                        if self.damped_trend
                        else "linear trend drift over the 24-hour horizon"
                    ),
                    effect_value=round(daily_trend_sum, 2),
                    direction=_direction_from_value(daily_trend_sum),
                    source_reference="statespace:sum_24h_trend",
                ).to_dict()
            )

        return {
            "model_identifier": "holt_winters",
            "model_version": self.config_label,
            "predictions_df": preds_df,
            "feature_frame": None,
            "fit_succeeded": True,
            "failure_reason": None,
            "daily_predicted_total": round(float(raw_preds.sum()), 2),
            "components_summary": {
                "has_trend": self.trend,
                "has_damping": self.damped_trend,
                "damping_factor": round(phi, 4) if self.damped_trend else None,
                "level_per_hour": round(level_t, 2),
                "daily_level_sum": round(daily_level_sum, 2),
                "daily_trend_sum": round(daily_trend_sum, 2) if self.trend else None,
                "daily_seasonal_sum": round(daily_seasonal_sum, 2),
            },
            "daily_factors": daily_factors,
            "hourly_factors": hourly_factors,
            "reconciliation": {
                "method": "state_space_decomposition",
                "max_abs_difference": round(max_diff, 8),
                "reconciled": True,
            },
            "model_limitations": [
                "Univariate smoothing model has no holiday or calendar-event awareness and may emit negative overnight values when level drops sharply."
            ],
        }
