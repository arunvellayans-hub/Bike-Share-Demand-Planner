"""Deterministic, offline natural-language templates and operator-text guardrails."""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from src.explainability.comparable_days import ComparableDayStats
from src.explainability.reliability import ReliabilityAssessment

FORBIDDEN_OPERATOR_TOKENS: tuple[str, ...] = (
    "lag_24",
    "lag_48",
    "lag_168",
    "rolling_mean_7d_same_hour",
    "rolling_mean_28d_same_hour",
    "rolling_std_7d_same_hour",
    "day_of_week",
    "day_of_month",
    "is_weekend",
    "is_holiday",
    "is_workingday",
    "weathersit",
    "atemp",
    "windspeed",
    "dteday",
    "pred_contrib",
    "casual",
    "registered",
    "cnt",
    "hum",
    "temp",
    "hr",
    "yr",
    "mnth",
)

_FORBIDDEN_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(tok) for tok in FORBIDDEN_OPERATOR_TOKENS) + r")\b",
    flags=re.IGNORECASE,
)


def validate_operator_text(text: str) -> None:
    """Raise ValueError if any technical feature or target identifier appears in text."""
    matches = _FORBIDDEN_PATTERN.findall(text)
    if matches:
        unique_hits = sorted({m.lower() for m in matches})
        raise ValueError(
            f"Operator-facing text exposed forbidden technical identifier(s): {unique_hits}"
        )


def _format_hour_label(hour: int) -> str:
    return f"{hour:02d}:00"


def _build_operator_recommendation(
    predicted_total: float | None,
    difference: float | None,
    peaks: Sequence[Mapping[str, Any]],
    reliability: ReliabilityAssessment,
    model_identifier: str,
) -> str:
    """Generate an actionable, model-grounded operator recommendation."""
    if predicted_total is None or not peaks:
        return (
            "Operational heuristic (not a learned model output): forecast coverage is incomplete for this day; "
            "verify recent system-wide demand manually and maintain baseline fleet distribution until full telemetry returns."
        )

    peak_hours_str = ", ".join(_format_hour_label(int(p["hour"])) for p in peaks)
    if reliability.status == "Less reliable":
        reasons_clean = "; ".join(r.rstrip(".") for r in reliability.reasons)
        return (
            f"Operational heuristic (not a learned model output): prioritize system-wide fleet rebalancing "
            f"1-2 hours ahead of predicted peak hours ({peak_hours_str}), while keeping a flexible crew on standby "
            f"because forecast reliability is reduced ({reasons_clean})."
        )

    if difference is not None and difference >= 300:
        return (
            f"Operational heuristic (not a learned model output): increase system-wide rebalancing capacity "
            f"1-2 hours ahead of predicted peak hours ({peak_hours_str}), as total displayed demand is forecast "
            f"to run {round(difference):,} rentals above comparable days."
        )
    if difference is not None and difference <= -300:
        return (
            f"Operational heuristic (not a learned model output): moderate system-wide staffing and rebalancing "
            f"intensity 1-2 hours ahead of predicted peak hours ({peak_hours_str}) compared with typical comparable days "
            f"({round(abs(difference)):,} fewer rentals expected)."
        )
    return (
        f"Operational heuristic (not a learned model output): maintain standard system-wide fleet rebalancing "
        f"1-2 hours ahead of predicted peak hours ({peak_hours_str}) under "
        f"{model_identifier.replace('_', ' ').title()} forecast guidance."
    )


def render_daily_explanation(
    model_identifier: str,
    forecast_date: str,
    predicted_daily_total: float | None,
    comparable_stats: ComparableDayStats,
    daily_factors: Sequence[Mapping[str, Any]],
    reliability: ReliabilityAssessment,
    adapter_payload: Mapping[str, Any],
    peaks: Sequence[Mapping[str, Any]],
    raw_predicted_daily_total: float | None = None,
    clipped_hours_count: int = 0,
    available_hours: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Build structured daily facts and deterministic operator-facing explanation."""
    if available_hours is None:
        avail_hours_list = list(range(24)) if predicted_daily_total is not None else []
    else:
        avail_hours_list = [int(h) for h in available_hours]

    if len(avail_hours_list) == 24:
        ref_total: float | None = comparable_stats.reference_daily_total
        matched_hours_count = 24 if ref_total is not None else 0
        comparison_scope = "full_24_hours" if ref_total is not None else "unavailable"
    elif 0 < len(avail_hours_list) < 24:
        matched_vals = [
            float(comparable_stats.hourly_reference_mean[h])
            for h in avail_hours_list
            if h in comparable_stats.hourly_reference_mean
        ]
        if len(matched_vals) == len(avail_hours_list):
            ref_total = round(sum(matched_vals), 2)
            matched_hours_count = len(avail_hours_list)
            comparison_scope = "matched_available_hours"
        else:
            ref_total = None
            matched_hours_count = len(matched_vals)
            comparison_scope = "unavailable"
    else:
        ref_total = None
        matched_hours_count = 0
        comparison_scope = "unavailable"

    difference: float | None = None
    pct_difference: float | None = None
    comparison_direction = "unavailable"

    if predicted_daily_total is not None and ref_total is not None:
        difference = round(predicted_daily_total - ref_total, 2)
        if ref_total > 0:
            pct_difference = round((difference / ref_total) * 100.0, 1)
        if abs(difference) < 50.0:
            comparison_direction = "in line with"
        elif difference > 0:
            comparison_direction = "higher than"
        else:
            comparison_direction = "lower than"

    sentences: list[str] = []

    if model_identifier == "seasonal_naive":
        avail_hrs = int(adapter_payload.get("available_hours_count", 0))
        missing_hrs = int(adapter_payload.get("missing_hours_count", 0))
        src_dates = ", ".join(adapter_payload.get("source_dates", []))
        if predicted_daily_total is None:
            sentences.append(
                f"For {forecast_date}, the Seasonal Naive baseline cannot produce a daily forecast "
                f"because all 24 hourly observations from 7 days earlier ({src_dates}) are missing."
            )
        else:
            sentences.append(
                f"For {forecast_date}, the Seasonal Naive baseline forecasts {predicted_daily_total:,.0f} "
                f"rentals across {avail_hrs} available hours by copying the observed hourly ridership from 7 days earlier ({src_dates})."
            )
            if missing_hrs > 0:
                sentences.append(
                    f"The baseline cannot provide a forecast for {missing_hrs} hour(s) because those observations from last week are missing."
                )
    elif model_identifier == "holt_winters":
        if not adapter_payload.get("fit_succeeded", False) or predicted_daily_total is None:
            sentences.append(
                f"For {forecast_date}, Holt-Winters could not generate a forecast because "
                f"{adapter_payload.get('failure_reason') or 'available history was insufficient'}."
            )
        else:
            comp = adapter_payload["components_summary"]
            sentences.append(
                f"For {forecast_date}, Holt-Winters forecasts {predicted_daily_total:,.0f} total rentals."
            )
            if ref_total is not None and difference is not None:
                sentences.append(
                    f"This is {comparison_direction} the {comparable_stats.comparable_day_count}-day comparable average "
                    f"of {ref_total:,.0f} rentals (difference: {difference:+,.0f} rentals"
                    + (f", {pct_difference:+.1f}%)." if pct_difference is not None else ").")
                )
            comp_parts = [
                f"an estimated baseline level of {comp['daily_level_sum']:,.0f} rentals over 24 hours",
                f"a net weekly seasonal adjustment of {comp['daily_seasonal_sum']:+,.0f} rentals",
            ]
            if comp.get("has_trend") and comp.get("daily_trend_sum") is not None:
                trend_desc = (
                    f"a damped trend contribution of {comp['daily_trend_sum']:+,.0f} rentals (damping {comp['damping_factor']:.2f})"
                    if comp.get("has_damping")
                    else f"a linear trend contribution of {comp['daily_trend_sum']:+,.0f} rentals"
                )
                comp_parts.append(trend_desc)
            if len(comp_parts) > 1:
                comp_joined = ", ".join(comp_parts[:-1]) + ", and " + comp_parts[-1]
            else:
                comp_joined = comp_parts[0]
            sentences.append(f"The state-space forecast combines {comp_joined}.")
    else:
        # LightGBM
        sentences.append(
            f"For {forecast_date}, LightGBM forecasts {predicted_daily_total:,.0f} total bike rentals."
        )
        if ref_total is not None and difference is not None:
            if comparison_scope == "matched_available_hours":
                sentences.append(
                    f"Historical demand comparison: across the same {matched_hours_count} matching available hour(s), "
                    f"this is {comparison_direction} the {comparable_stats.comparable_day_count}-day comparable historical average "
                    f"of {ref_total:,.0f} rentals (difference: {difference:+,.0f} rentals"
                    + (f", {pct_difference:+.1f}%)." if pct_difference is not None else ").")
                )
            else:
                sentences.append(
                    f"Historical demand comparison: this is {comparison_direction} the {comparable_stats.comparable_day_count}-day "
                    f"comparable historical average of {ref_total:,.0f} rentals (difference: {difference:+,.0f} rentals"
                    + (f", {pct_difference:+.1f}%)." if pct_difference is not None else ").")
                )
        bias_val = adapter_payload.get("daily_bias_term")
        bias_clause = (
            f"LightGBM's internal training expected-value baseline ({float(bias_val):,.0f} rentals over 24 hours, separate from the comparable historical average)"
            if bias_val is not None
            else "LightGBM's internal training expected-value baseline (separate from the comparable historical average)"
        )
        pos_factors = [f for f in daily_factors if f["direction"] == "positive"][:2]
        neg_factors = [f for f in daily_factors if f["direction"] == "negative"][:2]
        driver_clauses: list[str] = []
        if pos_factors:
            pos_txt = "; ".join(
                f"{f['display_label']} ({f['effect_value']:+,.0f} rentals)"
                for f in pos_factors
            )
            driver_clauses.append(f"strongest upward drivers are {pos_txt}")
        if neg_factors:
            neg_txt = "; ".join(
                f"{f['display_label']} ({f['effect_value']:+,.0f} rentals)"
                for f in neg_factors
            )
            driver_clauses.append(f"strongest downward drivers are {neg_txt}")
        if driver_clauses:
            sentences.append(
                f"Model attribution comparison (relative to {bias_clause}): {'; '.join(driver_clauses)}."
            )

    # Comparable-day fallback note for non-HW/LGBM or missing ref
    if model_identifier == "seasonal_naive" and ref_total is not None and difference is not None:
        if comparison_scope == "matched_available_hours":
            sentences.append(
                f"Across the same {matched_hours_count} matching available hour(s) on "
                f"{comparable_stats.comparable_day_count} comparable historical day(s), "
                f"average demand is {ref_total:,.0f} rentals (difference: {difference:+,.0f} rentals"
                + (f", {pct_difference:+.1f}%)." if pct_difference is not None else ").")
            )
        else:
            sentences.append(
                f"Across {comparable_stats.comparable_day_count} comparable historical day(s), "
                f"average daily demand is {ref_total:,.0f} rentals (difference: {difference:+,.0f} rentals"
                + (f", {pct_difference:+.1f}%)." if pct_difference is not None else ").")
            )

    # Explicit clipped-prediction disclosure only when negative raw hours were floored to 0
    if clipped_hours_count > 0 and predicted_daily_total is not None:
        raw_disp = (
            raw_predicted_daily_total
            if raw_predicted_daily_total is not None
            else predicted_daily_total
        )
        sentences.append(
            f"{clipped_hours_count} hourly raw model prediction(s) were negative before display adjustment "
            f"and are shown as 0 rentals (displayed total {predicted_daily_total:,.0f} vs. unadjusted raw "
            f"model total {raw_disp:,.0f}); the displayed daily total and peak rankings use the adjusted "
            "hourly predictions."
        )

    # Reliability clause
    sentences.append(
        f"Reliability assessment: {reliability.status}. " + " ".join(reliability.reasons)
    )

    summary_text = " ".join(sentences)
    recommendation_text = _build_operator_recommendation(
        predicted_total=predicted_daily_total,
        difference=difference,
        peaks=peaks,
        reliability=reliability,
        model_identifier=model_identifier,
    )

    validate_operator_text(summary_text)
    validate_operator_text(recommendation_text)

    bias_term = adapter_payload.get("daily_bias_term")
    return {
        "predicted_daily_total": predicted_daily_total,
        "raw_predicted_daily_total": raw_predicted_daily_total
        if raw_predicted_daily_total is not None
        else predicted_daily_total,
        "clipped_hours_count": int(clipped_hours_count),
        "comparable_reference_total": ref_total,
        "matched_hours_count": int(matched_hours_count),
        "comparison_scope": comparison_scope,
        "model_attribution_baseline": round(float(bias_term), 2) if bias_term is not None else None,
        "difference_in_rentals": difference,
        "percentage_difference": pct_difference,
        "comparison_direction": comparison_direction,
        "main_factors": list(daily_factors[:5]),
        "reliability_status": reliability.status,
        "reliability_reasons": list(reliability.reasons),
        "operator_summary": summary_text,
        "operator_recommendation": recommendation_text,
    }


def render_peak_explanation(
    model_identifier: str,
    rank: int,
    hour: int,
    target_timestamp: str,
    predicted_value: float,
    comparable_hour_mean: float | None,
    hour_payload: Mapping[str, Any],
    reliability: ReliabilityAssessment,
    raw_predicted_value: float | None = None,
) -> dict[str, Any]:
    """Render one model-faithful explanation for a predicted peak hour."""
    hour_str = _format_hour_label(hour)
    diff_vs_comp: float | None = None
    if comparable_hour_mean is not None:
        diff_vs_comp = round(predicted_value - comparable_hour_mean, 2)

    top_factors = list(hour_payload.get("top_factors", []))[:3]
    parts = [
        f"Peak #{rank} at {hour_str}: expected demand is {predicted_value:,.0f} rentals."
    ]
    if comparable_hour_mean is not None and diff_vs_comp is not None:
        parts.append(
            f"Comparable historical days average {comparable_hour_mean:,.0f} rentals at {hour_str} "
            f"({diff_vs_comp:+,.0f} rentals)."
        )

    if model_identifier == "seasonal_naive":
        src_ts = hour_payload.get("source_timestamp", "7 days earlier")
        parts.append(
            f"Seasonal Naive sets this forecast directly equal to the observed count from 7 days earlier ({src_ts})."
        )
    elif model_identifier == "holt_winters":
        lvl = hour_payload.get("level_component")
        seas = hour_payload.get("seasonal_component")
        trd = hour_payload.get("trend_component")
        comp_bits = [
            f"baseline level of {lvl:,.0f}",
            f"weekly-hourly seasonal adjustment of {seas:+,.0f}",
        ]
        if trd is not None:
            comp_bits.append(f"trend contribution of {trd:+,.1f}")
        parts.append(
            "Holt-Winters builds this peak from " + " and ".join([", ".join(comp_bits[:-1]), comp_bits[-1]]) + "."
            if len(comp_bits) > 1
            else ""
        )
    else:
        pos = [f for f in top_factors if f["direction"] == "positive"]
        neg = [f for f in top_factors if f["direction"] == "negative"]
        driver_bits: list[str] = []
        if pos:
            driver_bits.append(
                "upward contributions from "
                + ", ".join(f"{f['display_label']} ({f['effect_value']:+,.0f})" for f in pos[:2])
            )
        if neg:
            driver_bits.append(
                "offset by "
                + ", ".join(f"{f['display_label']} ({f['effect_value']:+,.0f})" for f in neg[:1])
            )
        if driver_bits:
            parts.append("Key LightGBM drivers: " + "; ".join(driver_bits) + ".")

    if reliability.status == "Less reliable":
        parts.append(f"Caution ({reliability.status}): {reliability.reasons[0]}")

    text = " ".join(p for p in parts if p)
    validate_operator_text(text)

    return {
        "rank": rank,
        "hour": hour,
        "target_timestamp": target_timestamp,
        "predicted_rentals": round(predicted_value, 2),
        "raw_predicted_rentals": round(
            raw_predicted_value if raw_predicted_value is not None else predicted_value, 2
        ),
        "comparable_hour_reference": comparable_hour_mean,
        "difference_vs_comparable": diff_vs_comp,
        "top_factors": top_factors,
        "uncertainty_warning": reliability.reasons[0] if reliability.status == "Less reliable" else None,
        "operator_explanation": text,
    }
