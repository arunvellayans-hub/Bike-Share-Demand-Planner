"""Model-faithful offline explainability package."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "ComparableDayStats": (
        "src.explainability.comparable_days",
        "ComparableDayStats",
    ),
    "compute_comparable_day_stats": (
        "src.explainability.comparable_days",
        "compute_comparable_day_stats",
    ),
    "ReliabilityAssessment": (
        "src.explainability.reliability",
        "ReliabilityAssessment",
    ),
    "assess_forecast_reliability": (
        "src.explainability.reliability",
        "assess_forecast_reliability",
    ),
    "FEATURE_DISPLAY_MAP": (
        "src.explainability.model_adapters",
        "FEATURE_DISPLAY_MAP",
    ),
    "HoltWintersExplanationAdapter": (
        "src.explainability.model_adapters",
        "HoltWintersExplanationAdapter",
    ),
    "LightGBMExplanationAdapter": (
        "src.explainability.model_adapters",
        "LightGBMExplanationAdapter",
    ),
    "SeasonalNaiveExplanationAdapter": (
        "src.explainability.model_adapters",
        "SeasonalNaiveExplanationAdapter",
    ),
    "FORBIDDEN_OPERATOR_TOKENS": (
        "src.explainability.templates",
        "FORBIDDEN_OPERATOR_TOKENS",
    ),
    "validate_operator_text": (
        "src.explainability.templates",
        "validate_operator_text",
    ),
    "EXPLANATION_VERSION": (
        "src.explainability.explanation_engine",
        "EXPLANATION_VERSION",
    ),
    "ExplanationEngine": (
        "src.explainability.explanation_engine",
        "ExplanationEngine",
    ),
    "run_explainability_pipeline": (
        "src.explainability.explanation_engine",
        "run_explainability_pipeline",
    ),
    "save_explanation_artifact": (
        "src.explainability.explanation_engine",
        "save_explanation_artifact",
    ),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    """Lazily expose package symbols so ``python -m src.explainability.<module>`` runs cleanly."""
    if name not in _EXPORTS:
        raise AttributeError(f"module 'src.explainability' has no attribute {name!r}")
    module_name, attr_name = _EXPORTS[name]
    module = import_module(module_name)
    return getattr(module, attr_name)
