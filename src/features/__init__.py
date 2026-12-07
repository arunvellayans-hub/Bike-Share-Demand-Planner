"""Origin-aware feature engineering package for the Bike-Share Demand Planner."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "CALENDAR_FEATURE_COLUMNS": (
        "src.features.calendar_features",
        "CALENDAR_FEATURE_COLUMNS",
    ),
    "extract_calendar_reference": (
        "src.features.calendar_features",
        "extract_calendar_reference",
    ),
    "generate_calendar_features": (
        "src.features.calendar_features",
        "generate_calendar_features",
    ),
    "IndexedTargetHistory": ("src.features.lag_features", "IndexedTargetHistory"),
    "LAG_FEATURE_COLUMNS": ("src.features.lag_features", "LAG_FEATURE_COLUMNS"),
    "build_target_history_index": (
        "src.features.lag_features",
        "build_target_history_index",
    ),
    "compute_historical_demand_features": (
        "src.features.lag_features",
        "compute_historical_demand_features",
    ),
    "FORBIDDEN_PREDICTOR_COLUMNS": (
        "src.features.feature_pipeline",
        "FORBIDDEN_PREDICTOR_COLUMNS",
    ),
    "HORIZON_HOURS": ("src.features.feature_pipeline", "HORIZON_HOURS"),
    "PREDICTOR_COLUMNS": ("src.features.feature_pipeline", "PREDICTOR_COLUMNS"),
    "build_horizon_timestamps": (
        "src.features.feature_pipeline",
        "build_horizon_timestamps",
    ),
    "build_supervised_dataset": (
        "src.features.feature_pipeline",
        "build_supervised_dataset",
    ),
    "generate_features_for_origin": (
        "src.features.feature_pipeline",
        "generate_features_for_origin",
    ),
    "get_predictor_columns": (
        "src.features.feature_pipeline",
        "get_predictor_columns",
    ),
    "list_midnight_origins": (
        "src.features.feature_pipeline",
        "list_midnight_origins",
    ),
    "run_feature_pipeline": (
        "src.features.feature_pipeline",
        "run_feature_pipeline",
    ),
    "validate_feature_leakage": (
        "src.features.feature_pipeline",
        "validate_feature_leakage",
    ),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    """Lazily expose package symbols so ``python -m src.features.<module>`` runs cleanly."""
    if name not in _EXPORTS:
        raise AttributeError(f"module 'src.features' has no attribute {name!r}")
    module_name, attr_name = _EXPORTS[name]
    module = import_module(module_name)
    return getattr(module, attr_name)
