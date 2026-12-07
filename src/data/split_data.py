"""Chronological train / validation / test splitting and Parquet persistence."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import importlib.util
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.load_data import load_config, load_hourly_data_from_config
from src.data.validate_data import (
    DEFAULT_NUMERIC_COLUMNS,
    EXPECTED_RAW_COLUMNS,
    ValidationReport,
    detect_missing_hours,
    save_audit_report,
    validate_hourly_data,
)


@dataclass(frozen=True)
class ChronologicalSplits:
    """Container for chronological train, validation, and test DataFrames."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    boundaries: dict[str, str]


def _ensure_parquet_engine() -> str:
    """Return an available Parquet engine or raise an informative ImportError."""
    for engine in ("pyarrow", "fastparquet"):
        if importlib.util.find_spec(engine) is not None:
            return engine
    raise ImportError(
        "Parquet support requires 'pyarrow' (recommended) or 'fastparquet', "
        "neither of which is installed in the current Python environment. "
        "Install it with: pip install pyarrow"
    )


def split_chronological(
    df: pd.DataFrame,
    timestamp_col: str = "timestamp",
    validation_days: int = 28,
    test_days: int = 28,
) -> ChronologicalSplits:
    """Split hourly data chronologically by calendar date without shuffling.

    - Test: final ``test_days`` calendar days ending at max calendar date.
    - Validation: preceding ``validation_days`` calendar days.
    - Train: all dates strictly before validation start.
    """
    if timestamp_col not in df.columns:
        raise ValueError(f"Timestamp column '{timestamp_col}' not found in DataFrame.")
    if df.empty:
        raise ValueError("Cannot split an empty DataFrame.")
    if validation_days <= 0 or test_days <= 0:
        raise ValueError("validation_days and test_days must be positive integers.")

    ts = pd.to_datetime(df[timestamp_col], errors="raise")
    if ts.isna().any():
        raise ValueError(f"Timestamp column '{timestamp_col}' contains NaT values.")
    if not ts.is_monotonic_increasing:
        raise ValueError(
            f"DataFrame must be sorted chronologically by '{timestamp_col}' before splitting."
        )

    calendar_dates = ts.dt.normalize()
    min_date = calendar_dates.min()
    max_date = calendar_dates.max()

    test_start = max_date - timedelta(days=test_days - 1)
    val_end = test_start - timedelta(days=1)
    val_start = val_end - timedelta(days=validation_days - 1)

    if val_start <= min_date:
        raise ValueError(
            f"Not enough calendar history ({min_date.date()} to {max_date.date()}) "
            f"for {validation_days} validation days and {test_days} test days."
        )

    train_mask = calendar_dates < val_start
    val_mask = (calendar_dates >= val_start) & (calendar_dates <= val_end)
    test_mask = calendar_dates >= test_start

    train_df = df.loc[train_mask].reset_index(drop=True)
    val_df = df.loc[val_mask].reset_index(drop=True)
    test_df = df.loc[test_mask].reset_index(drop=True)

    boundaries = {
        "train_start": min_date.strftime("%Y-%m-%d"),
        "train_end": (val_start - timedelta(days=1)).strftime("%Y-%m-%d"),
        "validation_start": val_start.strftime("%Y-%m-%d"),
        "validation_end": val_end.strftime("%Y-%m-%d"),
        "test_start": test_start.strftime("%Y-%m-%d"),
        "test_end": max_date.strftime("%Y-%m-%d"),
    }

    return ChronologicalSplits(
        train=train_df,
        validation=val_df,
        test=test_df,
        boundaries=boundaries,
    )


def summarize_splits(
    splits: ChronologicalSplits,
    timestamp_col: str = "timestamp",
) -> list[dict[str, Any]]:
    """Compute row count, date range, and missing-hour audit per split."""
    summaries: list[dict[str, Any]] = []
    for name, split_df in (
        ("Training", splits.train),
        ("Validation", splits.validation),
        ("Test", splits.test),
    ):
        ts = pd.to_datetime(split_df[timestamp_col])
        if ts.empty:
            summaries.append(
                {
                    "split": name,
                    "row_count": 0,
                    "date_start": None,
                    "date_end": None,
                    "expected_hourly_count": 0,
                    "missing_hour_count": 0,
                    "missing_hour_timestamps": [],
                }
            )
            continue

        # Evaluate missing hours across the full calendar day boundaries of the split
        split_start_midnight = ts.min().normalize()
        split_end_last_hour = ts.max().normalize() + timedelta(hours=23)
        full_calendar = pd.date_range(
            start=split_start_midnight, end=split_end_last_hour, freq="h"
        )
        missing_ts = full_calendar.difference(pd.DatetimeIndex(ts))
        _, _, _ = detect_missing_hours(ts)

        summaries.append(
            {
                "split": name,
                "row_count": int(len(split_df)),
                "date_start": ts.min().strftime("%Y-%m-%d"),
                "date_end": ts.max().strftime("%Y-%m-%d"),
                "expected_hourly_count": int(len(full_calendar)),
                "missing_hour_count": int(len(missing_ts)),
                "missing_hour_timestamps": [
                    item.strftime("%Y-%m-%d %H:%M:%S") for item in missing_ts
                ],
            }
        )
    return summaries


def save_splits_parquet(
    splits: ChronologicalSplits,
    output_dir: str | Path = "data/processed",
) -> dict[str, Path]:
    """Save train, validation, and test splits as Parquet files."""
    engine = _ensure_parquet_engine()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    saved_paths = {
        "train": out_path / "train.parquet",
        "validation": out_path / "validation.parquet",
        "test": out_path / "test.parquet",
    }

    splits.train.to_parquet(saved_paths["train"], index=False, engine=engine)
    splits.validation.to_parquet(saved_paths["validation"], index=False, engine=engine)
    splits.test.to_parquet(saved_paths["test"], index=False, engine=engine)
    return saved_paths


def run_data_pipeline(
    config_path: str | Path = "configs/config.yaml",
) -> tuple[ValidationReport, ChronologicalSplits, dict[str, Path], Path]:
    """Execute ingestion, validation, chronological splitting, and persistence."""
    config = load_config(config_path)
    paths_cfg = config.get("paths", {})
    data_cfg = config.get("data", {})
    split_cfg = config.get("split", {})

    df = load_hourly_data_from_config(config_path)

    report = validate_hourly_data(
        df,
        expected_columns=data_cfg.get("expected_columns", EXPECTED_RAW_COLUMNS),
        numeric_columns=data_cfg.get("numeric_cols", DEFAULT_NUMERIC_COLUMNS),
        timestamp_col=data_cfg.get("timestamp_col", "timestamp"),
        target_col=data_cfg.get("target_col", "cnt"),
        raise_on_error=True,
    )

    splits = split_chronological(
        df,
        timestamp_col=data_cfg.get("timestamp_col", "timestamp"),
        validation_days=int(split_cfg.get("validation_days", 28)),
        test_days=int(split_cfg.get("test_days", 28)),
    )
    split_summaries = summarize_splits(
        splits, timestamp_col=data_cfg.get("timestamp_col", "timestamp")
    )

    saved_parquets = save_splits_parquet(
        splits,
        output_dir=paths_cfg.get("processed_dir", "data/processed"),
    )
    audit_path = save_audit_report(
        report,
        output_path=paths_cfg.get("audit_report_path", "artifacts/data_audit_report.md"),
        split_summaries=split_summaries,
    )
    return report, splits, saved_parquets, audit_path


if __name__ == "__main__":
    audit_report, data_splits, parquet_paths, report_file = run_data_pipeline()
    print(f"Validation valid: {audit_report.is_valid}")
    print(
        f"Rows: {audit_report.row_count}, "
        f"Original columns: {audit_report.original_column_count}, "
        f"Missing hours: {audit_report.missing_hour_count}"
    )
    for split_summary in summarize_splits(data_splits):
        print(
            f"{split_summary['split']}: {split_summary['row_count']} rows "
            f"({split_summary['date_start']} to {split_summary['date_end']}), "
            f"missing hours: {split_summary['missing_hour_count']}"
        )
    print(f"Saved Parquet files: { {k: str(v) for k, v in parquet_paths.items()} }")
    print(f"Saved audit report: {report_file}")
