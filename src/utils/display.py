"""Presentation-layer non-negative display transformation for demand forecasts.

Raw model predictions (``raw_prediction``) are preserved untouched for evaluation
metrics, TreeSHAP ``pred_contrib`` reconciliation, and state-space component
decompositions. For operator-facing displays, peak ranking, and staffing
recommendations, ``display_prediction = max(0.0, raw_prediction)`` is computed
for available forecasts while unavailable/missing predictions remain ``NaN``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def to_display_prediction(
    raw_prediction: float | None,
    prediction_available: bool = True,
) -> tuple[float | None, bool, str]:
    """Convert a single raw prediction into ``(display_prediction, was_clipped, status)``.

    Unavailable or non-finite predictions remain ``None`` and are never converted
    to zero.
    """
    if not prediction_available or raw_prediction is None or not np.isfinite(raw_prediction):
        return None, False, "Unavailable"

    raw_val = float(raw_prediction)
    if raw_val < 0.0:
        return 0.0, True, "Clipped to zero"
    return raw_val, False, "Available"


def apply_non_negative_display_layer(
    forecast_df: pd.DataFrame,
    raw_col: str = "prediction",
    available_col: str = "prediction_available",
) -> pd.DataFrame:
    """Return a copy of ``forecast_df`` with separate raw and non-negative display columns.

    Preserves ``raw_prediction`` (and original ``prediction``) unchanged.
    Missing/unavailable forecasts retain ``NaN`` in ``display_prediction`` and
    are labeled ``"Unavailable"`` rather than converted to zero.
    """
    if raw_col not in forecast_df.columns:
        raise ValueError(f"Forecast DataFrame missing required column '{raw_col}'.")

    result = forecast_df.copy()
    raw_vals = pd.to_numeric(result[raw_col], errors="coerce").to_numpy(dtype="float64")
    if available_col in result.columns:
        avail_mask = result[available_col].fillna(False).to_numpy(dtype=bool) & np.isfinite(
            raw_vals
        )
    else:
        avail_mask = np.isfinite(raw_vals)

    display_vals = np.full(len(result), np.nan, dtype="float64")
    clipped_mask = np.zeros(len(result), dtype=bool)
    statuses = np.full(len(result), "Unavailable", dtype=object)

    if avail_mask.any():
        avail_raw = raw_vals[avail_mask]
        neg_sub = avail_raw < 0.0
        clipped_mask[avail_mask] = neg_sub
        display_vals[avail_mask] = np.maximum(0.0, avail_raw)
        avail_statuses = np.where(neg_sub, "Clipped to zero", "Available")
        statuses[avail_mask] = avail_statuses

    result["raw_prediction"] = raw_vals
    result["display_prediction"] = display_vals
    result["was_clipped"] = clipped_mask
    result["display_status"] = pd.Series(statuses, index=result.index, dtype="object")
    return result
