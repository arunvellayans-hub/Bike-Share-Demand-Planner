"""Editorial-style operational summary hierarchy for Daily Planning."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import streamlit as st

from app.theme import COLORS, reliability_badge_colors, render_pill


def _fmt_num(val: float | int | None, decimals: int = 0) -> str:
    if val is None or pd.isna(val):
        return "Unavailable"
    if decimals == 0:
        return f"{val:,.0f}"
    return f"{val:,.{decimals}f}"


def compute_actual_daily_summary(hourly_df: pd.DataFrame) -> tuple[float | None, int, list[str]]:
    """Return (observed_sum_or_none, observed_hour_count, missing_hour_labels)."""
    avail_mask = hourly_df["actual_available"].astype(bool)
    avail_count = int(avail_mask.sum())
    missing_labels = hourly_df.loc[~avail_mask, "hour_label"].tolist() if "hour_label" in hourly_df.columns else []
    if avail_count == 0:
        return None, 0, missing_labels
    observed_sum = float(hourly_df.loc[avail_mask, "actual"].sum())
    return observed_sum, avail_count, missing_labels


def render_summary_strip(
    hourly_df: pd.DataFrame,
    explanation: dict[str, Any],
) -> None:
    """Render an editorial summary with primary operational figures above secondary metadata."""
    daily = explanation.get("daily_explanation", {})
    peaks = explanation.get("top_three_peaks", [])
    comp = explanation.get("comparable_day_stats", {})

    disp_total = daily.get("predicted_daily_total")
    raw_total = daily.get("raw_predicted_daily_total")
    clipped_count = int(daily.get("clipped_hours_count", 0) or 0)
    pred_avail_count = int(hourly_df["prediction_available"].sum())
    missing_pred_count = 24 - pred_avail_count

    # Primary 1: Predicted daily rentals
    pred_headline = f"{_fmt_num(disp_total, 0)} rentals" if disp_total is not None else "Unavailable"
    pred_notes: list[str] = []
    if missing_pred_count > 0:
        pred_notes.append(f"Partial forecast ({pred_avail_count}/24 hrs available)")
    if clipped_count > 0 and raw_total is not None:
        pred_notes.append(f"{clipped_count} hr(s) clipped to 0 (raw total {_fmt_num(raw_total, 0)})")
    if not pred_notes:
        pred_notes.append("Full 24-hour horizon")
    pred_sub = " · ".join(pred_notes)

    # Primary 2: Actual daily rentals (when available, with explicit coverage disclosure)
    obs_sum, act_avail_count, missing_act_hrs = compute_actual_daily_summary(hourly_df)
    if obs_sum is None:
        act_headline = "Unavailable"
        act_sub = "0/24 hours observed"
    elif act_avail_count < 24:
        missing_str = ", ".join(missing_act_hrs) if missing_act_hrs else f"{24 - act_avail_count} hr(s)"
        act_headline = f"{_fmt_num(obs_sum, 0)} rentals (partial)"
        act_sub = f"Observed sum across {act_avail_count}/24 hrs; missing {missing_str}"
    else:
        act_headline = f"{_fmt_num(obs_sum, 0)} rentals"
        act_sub = "Complete 24/24 hours observed"

    # Primary 3: Highest predicted demand hour
    top_peak = peaks[0] if peaks else None
    if top_peak is not None:
        hr = int(top_peak["hour"])
        pk_val = _fmt_num(top_peak.get("predicted_rentals"), 0)
        pk_headline = f"{hr:02d}:00 · {pk_val}"
        pk_ref = top_peak.get("comparable_hour_reference")
        pk_diff = top_peak.get("difference_vs_comparable")
        if pk_ref is not None and pk_diff is not None:
            sign = "+" if pk_diff >= 0 else ""
            pk_sub = f"{sign}{_fmt_num(pk_diff, 0)} vs. {_fmt_num(pk_ref, 0)} comparable-hr avg"
        else:
            pk_sub = "Highest predicted demand hour"
    else:
        pk_headline = "Unavailable"
        pk_sub = "No predicted peak available"

    # Secondary metadata row
    rel_status = str(daily.get("reliability_status", "Unknown"))
    rel_fg, rel_bg = reliability_badge_colors(rel_status)
    rel_pill = render_pill(rel_status, rel_fg, rel_bg)

    comp_ref = daily.get("comparable_reference_total")
    diff_val = daily.get("difference_in_rentals")
    pct_diff = daily.get("percentage_difference")
    comp_scope = daily.get("comparison_scope", "full_24_hours")
    matched_hrs = daily.get("matched_hours_count")
    comp_count = int(comp.get("comparable_day_count", 0) or 0)
    scope_note = (
        f"matched {int(matched_hrs)}/24 hrs; "
        if comp_scope == "matched_available_hours" and matched_hrs is not None
        else ""
    )
    if comp_ref is not None and diff_val is not None and pct_diff is not None:
        sign = "+" if diff_val >= 0 else ""
        comp_text = f"{_fmt_num(comp_ref, 0)} rentals ({scope_note}{comp_count} days; forecast {sign}{_fmt_num(diff_val, 0)}, {sign}{pct_diff:.1f}%)"
    elif comp_ref is not None:
        comp_text = f"{_fmt_num(comp_ref, 0)} rentals ({scope_note}{comp_count} comparable days)"
    else:
        comp_text = "Unavailable"

    st.markdown(
        f"""
        <div class="bsd-surface" style="margin-bottom:4px;">
            <div class="bsd-editorial-primary">
                <div>
                    <div class="bsd-kicker">Predicted Daily Demand</div>
                    <div class="bsd-primary-val">{html.escape(pred_headline)}</div>
                    <div class="bsd-sub">{html.escape(pred_sub)}</div>
                </div>
                <div>
                    <div class="bsd-kicker">Actual Daily Demand</div>
                    <div class="bsd-primary-val">{html.escape(act_headline)}</div>
                    <div class="bsd-sub">{html.escape(act_sub)}</div>
                </div>
                <div>
                    <div class="bsd-kicker">Highest Predicted Hour</div>
                    <div class="bsd-primary-val">{html.escape(pk_headline)}</div>
                    <div class="bsd-sub">{html.escape(pk_sub)}</div>
                </div>
            </div>
            <div class="bsd-editorial-secondary">
                <span><strong style="color:{COLORS["ink"]};">Reliability:</strong> {rel_pill}</span>
                <span><strong style="color:{COLORS["ink"]};">Prediction coverage:</strong> <span class="bsd-tabular">{pred_avail_count}/24 hrs</span></span>
                <span><strong style="color:{COLORS["ink"]};">Evaluation coverage:</strong> <span class="bsd-tabular">{act_avail_count}/24 hrs</span></span>
                <span><strong style="color:{COLORS["ink"]};">Comparable baseline:</strong> {html.escape(comp_text)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
