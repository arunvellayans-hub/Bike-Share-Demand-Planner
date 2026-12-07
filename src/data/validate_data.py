"""Data validation and hourly calendar audit utilities."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

EXPECTED_RAW_COLUMNS: tuple[str, ...] = (
    "instant",
    "dteday",
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
    "casual",
    "registered",
    "cnt",
)

DEFAULT_NUMERIC_COLUMNS: tuple[str, ...] = (
    "instant",
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
    "casual",
    "registered",
    "cnt",
)


@dataclass
class ValidationReport:
    """Structured audit and validation report for hourly bike-sharing data."""

    row_count: int
    original_column_count: int
    total_column_count: int
    date_start: str | None
    date_end: str | None
    timestamp_start: str | None
    timestamp_end: str | None
    missing_required_columns: list[str]
    duplicate_timestamp_count: int
    duplicate_timestamps: list[str]
    is_chronologically_ordered: bool
    negative_target_count: int
    invalid_numeric_columns: list[str]
    infinite_value_columns: list[str]
    missing_cell_count: int
    missing_cells_by_column: dict[str, int]
    expected_hourly_count: int
    missing_hour_count: int
    missing_hour_dates: dict[str, int]
    missing_hour_timestamps: list[str]
    validation_errors: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        """Return True when all structural and data-integrity checks pass."""
        return len(self.validation_errors) == 0

    def to_dict(self) -> dict[str, Any]:
        """Convert report to a plain dictionary."""
        payload = asdict(self)
        payload["is_valid"] = self.is_valid
        return payload


def detect_missing_hours(
    timestamps: pd.Series,
    freq: str = "h",
) -> tuple[int, list[pd.Timestamp], dict[str, int]]:
    """Compare observed timestamps against a complete hourly calendar.

    Returns ``(expected_count, missing_timestamps, missing_counts_by_date)``.
    Missing timestamps are never zero-filled or dropped.
    """
    clean_ts = pd.to_datetime(timestamps.dropna()).drop_duplicates().sort_values()
    if clean_ts.empty:
        return 0, [], {}

    full_calendar = pd.date_range(
        start=clean_ts.iloc[0],
        end=clean_ts.iloc[-1],
        freq=freq,
    )
    missing_index = full_calendar.difference(pd.DatetimeIndex(clean_ts))
    missing_list = list(missing_index)

    missing_by_date: dict[str, int] = {}
    for ts in missing_list:
        date_key = ts.strftime("%Y-%m-%d")
        missing_by_date[date_key] = missing_by_date.get(date_key, 0) + 1

    return len(full_calendar), missing_list, missing_by_date


def validate_hourly_data(
    df: pd.DataFrame,
    expected_columns: Sequence[str] = EXPECTED_RAW_COLUMNS,
    numeric_columns: Sequence[str] = DEFAULT_NUMERIC_COLUMNS,
    timestamp_col: str = "timestamp",
    target_col: str = "cnt",
    raise_on_error: bool = False,
) -> ValidationReport:
    """Validate schema, timestamp integrity, types, missing cells, and missing hours."""
    validation_errors: list[str] = []

    required_cols = list(expected_columns)
    if timestamp_col not in required_cols:
        required_cols_with_ts = required_cols + [timestamp_col]
    else:
        required_cols_with_ts = required_cols

    missing_required_columns = [
        col for col in required_cols_with_ts if col not in df.columns
    ]
    if missing_required_columns:
        validation_errors.append(
            f"Missing required columns: {missing_required_columns}"
        )

    original_cols_present = [col for col in expected_columns if col in df.columns]
    row_count = int(len(df))
    original_column_count = int(len(original_cols_present))
    total_column_count = int(len(df.columns))

    # Missing cell audit over original columns present in df (and timestamp if present)
    audit_cols = original_cols_present + (
        [timestamp_col] if timestamp_col in df.columns and timestamp_col not in original_cols_present else []
    )
    missing_cells_by_column = {
        col: int(df[col].isna().sum())
        for col in audit_cols
        if int(df[col].isna().sum()) > 0
    }
    missing_cell_count = int(
        sum(int(df[col].isna().sum()) for col in original_cols_present)
    )

    # Numeric type validation
    invalid_numeric_columns: list[str] = []
    infinite_value_columns: list[str] = []
    for col in numeric_columns:
        if col not in df.columns:
            continue
        if not pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col]):
            invalid_numeric_columns.append(col)
        else:
            values = df[col].to_numpy(dtype="float64", na_value=np.nan)
            if np.isinf(values).any():
                infinite_value_columns.append(col)

    if invalid_numeric_columns:
        validation_errors.append(
            f"Non-numeric columns detected: {invalid_numeric_columns}"
        )
    if infinite_value_columns:
        validation_errors.append(
            f"Infinite values detected in columns: {infinite_value_columns}"
        )

    # Target non-negativity
    negative_target_count = 0
    if target_col in df.columns:
        if target_col not in invalid_numeric_columns:
            neg_mask = df[target_col].dropna() < 0
            negative_target_count = int(neg_mask.sum())
            if negative_target_count > 0:
                validation_errors.append(
                    f"Target '{target_col}' has {negative_target_count} negative values."
                )

    # Timestamp checks
    date_start: str | None = None
    date_end: str | None = None
    timestamp_start: str | None = None
    timestamp_end: str | None = None
    duplicate_timestamp_count = 0
    duplicate_timestamps: list[str] = []
    is_chronologically_ordered = False
    expected_hourly_count = 0
    missing_hour_count = 0
    missing_hour_dates: dict[str, int] = {}
    missing_hour_timestamps: list[str] = []

    if timestamp_col in df.columns:
        ts_series = df[timestamp_col]
        if not pd.api.types.is_datetime64_any_dtype(ts_series):
            try:
                ts_series = pd.to_datetime(ts_series, errors="raise")
            except Exception as exc:  # noqa: BLE001
                validation_errors.append(
                    f"Timestamp column '{timestamp_col}' could not be parsed: {exc}"
                )
                ts_series = pd.Series(dtype="datetime64[ns]")

        if not ts_series.empty:
            if ts_series.isna().any():
                validation_errors.append(
                    f"Timestamp column '{timestamp_col}' contains {int(ts_series.isna().sum())} NaT values."
                )

            non_null_ts = ts_series.dropna()
            if not non_null_ts.empty:
                timestamp_start = non_null_ts.min().strftime("%Y-%m-%d %H:%M:%S")
                timestamp_end = non_null_ts.max().strftime("%Y-%m-%d %H:%M:%S")
                date_start = non_null_ts.min().strftime("%Y-%m-%d")
                date_end = non_null_ts.max().strftime("%Y-%m-%d")

                dup_mask = ts_series.duplicated(keep=False) & ts_series.notna()
                duplicate_timestamp_count = int(ts_series.dropna().duplicated().sum())
                if duplicate_timestamp_count > 0:
                    duplicate_timestamps = sorted(
                        {
                            ts.strftime("%Y-%m-%d %H:%M:%S")
                            for ts in ts_series[dup_mask]
                        }
                    )
                    validation_errors.append(
                        f"Found {duplicate_timestamp_count} duplicate timestamps."
                    )

                is_chronologically_ordered = bool(non_null_ts.is_monotonic_increasing)
                if not is_chronologically_ordered:
                    validation_errors.append(
                        f"Timestamp column '{timestamp_col}' is not chronologically ordered."
                    )

                expected_hourly_count, missing_ts, missing_hour_dates = (
                    detect_missing_hours(non_null_ts)
                )
                missing_hour_count = len(missing_ts)
                missing_hour_timestamps = [
                    ts.strftime("%Y-%m-%d %H:%M:%S") for ts in missing_ts
                ]

    report = ValidationReport(
        row_count=row_count,
        original_column_count=original_column_count,
        total_column_count=total_column_count,
        date_start=date_start,
        date_end=date_end,
        timestamp_start=timestamp_start,
        timestamp_end=timestamp_end,
        missing_required_columns=missing_required_columns,
        duplicate_timestamp_count=duplicate_timestamp_count,
        duplicate_timestamps=duplicate_timestamps,
        is_chronologically_ordered=is_chronologically_ordered,
        negative_target_count=negative_target_count,
        invalid_numeric_columns=invalid_numeric_columns,
        infinite_value_columns=infinite_value_columns,
        missing_cell_count=missing_cell_count,
        missing_cells_by_column=missing_cells_by_column,
        expected_hourly_count=expected_hourly_count,
        missing_hour_count=missing_hour_count,
        missing_hour_dates=missing_hour_dates,
        missing_hour_timestamps=missing_hour_timestamps,
        validation_errors=validation_errors,
    )

    if raise_on_error and not report.is_valid:
        raise ValueError(
            "Hourly dataset validation failed: " + "; ".join(report.validation_errors)
        )

    return report


def format_audit_report(
    report: ValidationReport,
    split_summaries: list[dict[str, Any]] | None = None,
) -> str:
    """Format a human-readable Markdown audit report."""
    lines = [
        "# Bike-Share Hourly Dataset Audit Report",
        "",
        "## Dataset Summary",
        f"- **Validation status:** {'PASS' if report.is_valid else 'FAIL'}",
        f"- **Row count:** {report.row_count:,}",
        f"- **Original CSV column count:** {report.original_column_count}",
        f"- **Columns with constructed timestamp:** {report.total_column_count}",
        f"- **Date range:** {report.date_start} to {report.date_end}",
        f"- **Timestamp range:** {report.timestamp_start} to {report.timestamp_end}",
        "",
        "## Integrity Checks",
        f"- **Missing required columns:** {len(report.missing_required_columns)}"
        + (
            f" ({', '.join(report.missing_required_columns)})"
            if report.missing_required_columns
            else ""
        ),
        f"- **Duplicate timestamp count:** {report.duplicate_timestamp_count}",
        f"- **Chronologically ordered:** {report.is_chronologically_ordered}",
        f"- **Negative target (`cnt`) count:** {report.negative_target_count}",
        f"- **Invalid numeric columns:** {len(report.invalid_numeric_columns)}"
        + (
            f" ({', '.join(report.invalid_numeric_columns)})"
            if report.invalid_numeric_columns
            else ""
        ),
        f"- **Missing cells in existing CSV rows:** {report.missing_cell_count}",
        "",
        "## Hourly Calendar Coverage",
        f"- **Expected hourly timestamps in calendar:** {report.expected_hourly_count:,}",
        f"- **Observed hourly timestamps:** {report.expected_hourly_count - report.missing_hour_count:,}",
        f"- **Missing hourly timestamps:** {report.missing_hour_count}",
        "- **Missing-hour policy:** Preserved as gaps (never zero-filled or dropped).",
    ]

    if report.validation_errors:
        lines.extend(["", "## Validation Errors"])
        for err in report.validation_errors:
            lines.append(f"- {err}")

    if report.missing_cells_by_column:
        lines.extend(["", "## Missing Cells by Column"])
        for col, count in report.missing_cells_by_column.items():
            lines.append(f"- `{col}`: {count}")

    if split_summaries:
        lines.extend(
            [
                "",
                "## Chronological Split Summary",
                "| Split | Rows | Date Range | Expected Hours | Missing Hours |",
                "|---|---:|---|---:|---:|",
            ]
        )
        for item in split_summaries:
            lines.append(
                f"| {item['split']} | {item['row_count']:,} | "
                f"{item['date_start']} to {item['date_end']} | "
                f"{item['expected_hourly_count']:,} | {item['missing_hour_count']} |"
            )

    if report.missing_hour_dates:
        lines.extend(
            [
                "",
                "## Missing-Hour Dates",
                "| Date | Missing Hours |",
                "|---|---:|",
            ]
        )
        for date_str, count in report.missing_hour_dates.items():
            lines.append(f"| {date_str} | {count} |")

    if report.missing_hour_timestamps:
        lines.extend(["", "## Missing Hourly Timestamps"])
        for ts_str in report.missing_hour_timestamps:
            lines.append(f"- {ts_str}")

    lines.append("")
    return "\n".join(lines)


def save_audit_report(
    report: ValidationReport,
    output_path: str | Path = "artifacts/data_audit_report.md",
    split_summaries: list[dict[str, Any]] | None = None,
) -> Path:
    """Write the Markdown audit report to disk and return the saved path."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = format_audit_report(report, split_summaries=split_summaries)
    path.write_text(content, encoding="utf-8")
    return path
