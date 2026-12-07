"""Data ingestion, validation, and chronological splitting package."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "LEAKAGE_COLUMNS": ("src.data.load_data", "LEAKAGE_COLUMNS"),
    "TARGET_COLUMN": ("src.data.load_data", "TARGET_COLUMN"),
    "construct_hourly_timestamp": ("src.data.load_data", "construct_hourly_timestamp"),
    "load_config": ("src.data.load_data", "load_config"),
    "load_hourly_data_from_config": ("src.data.load_data", "load_hourly_data_from_config"),
    "load_hourly_data_from_zip": ("src.data.load_data", "load_hourly_data_from_zip"),
    "resolve_dataset_zip_path": ("src.data.load_data", "resolve_dataset_zip_path"),
    "ValidationReport": ("src.data.validate_data", "ValidationReport"),
    "detect_missing_hours": ("src.data.validate_data", "detect_missing_hours"),
    "format_audit_report": ("src.data.validate_data", "format_audit_report"),
    "save_audit_report": ("src.data.validate_data", "save_audit_report"),
    "validate_hourly_data": ("src.data.validate_data", "validate_hourly_data"),
    "ChronologicalSplits": ("src.data.split_data", "ChronologicalSplits"),
    "run_data_pipeline": ("src.data.split_data", "run_data_pipeline"),
    "save_splits_parquet": ("src.data.split_data", "save_splits_parquet"),
    "split_chronological": ("src.data.split_data", "split_chronological"),
    "summarize_splits": ("src.data.split_data", "summarize_splits"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    """Lazily expose package symbols so ``python -m src.data.<module>`` runs cleanly."""
    if name not in _EXPORTS:
        raise AttributeError(f"module 'src.data' has no attribute {name!r}")
    module_name, attr_name = _EXPORTS[name]
    module = import_module(module_name)
    return getattr(module, attr_name)
