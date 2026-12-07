"""Forecasting models package for the Bike-Share Demand Planner."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "SeasonalNaiveForecaster": (
        "src.models.seasonal_naive",
        "SeasonalNaiveForecaster",
    ),
    "attach_actuals": ("src.models.seasonal_naive", "attach_actuals"),
    "evaluate_rolling_origin": (
        "src.models.seasonal_naive",
        "evaluate_rolling_origin",
    ),
    "run_seasonal_naive_pipeline": (
        "src.models.seasonal_naive",
        "run_seasonal_naive_pipeline",
    ),
    "LightGBMForecaster": ("src.models.lightgbm_model", "LightGBMForecaster"),
    "build_model_comparison_table": (
        "src.models.lightgbm_model",
        "build_model_comparison_table",
    ),
    "run_lightgbm_pipeline": (
        "src.models.lightgbm_model",
        "run_lightgbm_pipeline",
    ),
    "tune_lightgbm_on_validation": (
        "src.models.lightgbm_model",
        "tune_lightgbm_on_validation",
    ),
    "verify_split_leakage_safety": (
        "src.models.lightgbm_model",
        "verify_split_leakage_safety",
    ),
    "HoltWintersForecaster": ("src.models.holt_winters", "HoltWintersForecaster"),
    "reconstruct_holt_winters_from_metrics_json": (
        "src.models.holt_winters",
        "reconstruct_holt_winters_from_metrics_json",
    ),
    "evaluate_holt_winters_rolling_origin": (
        "src.models.holt_winters",
        "evaluate_holt_winters_rolling_origin",
    ),
    "run_holt_winters_pipeline": (
        "src.models.holt_winters",
        "run_holt_winters_pipeline",
    ),
    "tune_holt_winters_on_validation": (
        "src.models.holt_winters",
        "tune_holt_winters_on_validation",
    ),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    """Lazily expose package symbols so ``python -m src.models.<module>`` runs cleanly."""
    if name not in _EXPORTS:
        raise AttributeError(f"module 'src.models' has no attribute {name!r}")
    module_name, attr_name = _EXPORTS[name]
    module = import_module(module_name)
    return getattr(module, attr_name)
