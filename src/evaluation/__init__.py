"""Evaluation metrics package for the Bike-Share Demand Planner."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "compute_forecast_metrics": ("src.evaluation.metrics", "compute_forecast_metrics"),
    "save_metrics_json": ("src.evaluation.metrics", "save_metrics_json"),
    "align_common_evaluation_subset": (
        "src.evaluation.model_selection",
        "align_common_evaluation_subset",
    ),
    "compute_file_sha256": (
        "src.evaluation.model_selection",
        "compute_file_sha256",
    ),
    "compute_percentage_improvement": (
        "src.evaluation.model_selection",
        "compute_percentage_improvement",
    ),
    "evaluate_models_on_split": (
        "src.evaluation.model_selection",
        "evaluate_models_on_split",
    ),
    "recalculate_metrics_from_forecasts": (
        "src.evaluation.model_selection",
        "recalculate_metrics_from_forecasts",
    ),
    "run_model_selection_pipeline": (
        "src.evaluation.model_selection",
        "run_model_selection_pipeline",
    ),
    "select_final_model_from_validation": (
        "src.evaluation.model_selection",
        "select_final_model_from_validation",
    ),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    """Lazily expose package symbols."""
    if name not in _EXPORTS:
        raise AttributeError(f"module 'src.evaluation' has no attribute {name!r}")
    module_name, attr_name = _EXPORTS[name]
    module = import_module(module_name)
    return getattr(module, attr_name)
