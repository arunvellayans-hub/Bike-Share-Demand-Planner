"""Utility helpers for the Bike-Share Demand Planner."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "apply_non_negative_display_layer": (
        "src.utils.display",
        "apply_non_negative_display_layer",
    ),
    "to_display_prediction": (
        "src.utils.display",
        "to_display_prediction",
    ),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module 'src.utils' has no attribute {name!r}")
    module_name, attr_name = _EXPORTS[name]
    module = import_module(module_name)
    return getattr(module, attr_name)
