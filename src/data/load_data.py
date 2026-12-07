"""Data ingestion utilities for the Bike-Share Demand Planner."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import zipfile

import pandas as pd
import yaml

TARGET_COLUMN = "cnt"
LEAKAGE_COLUMNS: tuple[str, ...] = ("casual", "registered")
DEFAULT_ZIP_MEMBER = "hour.csv"


def load_config(config_path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    """Load YAML project configuration from disk."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration at {path} must deserialize to a mapping.")
    return config


def resolve_dataset_zip_path(
    zip_path: str | Path | None = None,
    raw_dir: str | Path = "data/raw",
    member_name: str = DEFAULT_ZIP_MEMBER,
) -> Path:
    """Locate the dataset ZIP archive containing ``member_name``."""
    if zip_path is not None:
        candidate = Path(zip_path)
        if candidate.is_file():
            return candidate
        if candidate.is_dir():
            raw_dir = candidate
        else:
            raise FileNotFoundError(f"Dataset ZIP file not found: {candidate}")

    raw_path = Path(raw_dir)
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw data directory not found: {raw_path}")

    zip_candidates = sorted(raw_path.glob("*.zip"))
    for candidate in zip_candidates:
        with zipfile.ZipFile(candidate, "r") as archive:
            if member_name in archive.namelist():
                return candidate

    raise FileNotFoundError(
        f"No ZIP archive containing '{member_name}' found in '{raw_path}'."
    )


def construct_hourly_timestamp(
    df: pd.DataFrame,
    date_col: str = "dteday",
    hour_col: str = "hr",
    timestamp_col: str = "timestamp",
) -> pd.DataFrame:
    """Construct a ``datetime64[ns]`` timestamp column from date and hour columns."""
    missing = [col for col in (date_col, hour_col) if col not in df.columns]
    if missing:
        raise ValueError(f"Cannot construct timestamp; missing columns: {missing}")

    result = df.copy()
    parsed_dates = pd.to_datetime(result[date_col], errors="raise")
    parsed_hours = pd.to_numeric(result[hour_col], errors="raise")

    if parsed_hours.isna().any():
        raise ValueError(f"Column '{hour_col}' contains missing values.")
    if ((parsed_hours < 0) | (parsed_hours > 23)).any():
        raise ValueError(f"Column '{hour_col}' must be within [0, 23].")
    if (parsed_hours % 1 != 0).any():
        raise ValueError(f"Column '{hour_col}' must contain integer hour values.")

    result[timestamp_col] = parsed_dates + pd.to_timedelta(
        parsed_hours.astype("int64"), unit="h"
    )
    return result


def load_hourly_data_from_zip(
    zip_path: str | Path | None = None,
    raw_dir: str | Path = "data/raw",
    member_name: str = DEFAULT_ZIP_MEMBER,
    date_col: str = "dteday",
    hour_col: str = "hr",
    timestamp_col: str = "timestamp",
) -> pd.DataFrame:
    """Read ``hour.csv`` directly from a ZIP archive, add timestamp, and sort chronologically.

    All original CSV columns (including ``cnt``, ``casual``, and ``registered``) are
    preserved in the returned DataFrame. Downstream modeling code must never use
    ``casual`` or ``registered`` as predictors.
    """
    resolved_zip = resolve_dataset_zip_path(
        zip_path=zip_path, raw_dir=raw_dir, member_name=member_name
    )

    with zipfile.ZipFile(resolved_zip, "r") as archive:
        if member_name not in archive.namelist():
            raise FileNotFoundError(
                f"Member '{member_name}' not found inside ZIP '{resolved_zip}'."
            )
        with archive.open(member_name, "r") as csv_stream:
            raw_df = pd.read_csv(csv_stream)

    df_with_ts = construct_hourly_timestamp(
        raw_df,
        date_col=date_col,
        hour_col=hour_col,
        timestamp_col=timestamp_col,
    )
    sorted_df = df_with_ts.sort_values(timestamp_col, kind="mergesort").reset_index(
        drop=True
    )
    return sorted_df


def load_hourly_data_from_config(
    config_path: str | Path = "configs/config.yaml",
) -> pd.DataFrame:
    """Load the hourly bike-sharing dataset using settings from ``config.yaml``."""
    config = load_config(config_path)
    paths_cfg = config.get("paths", {})
    data_cfg = config.get("data", {})

    return load_hourly_data_from_zip(
        zip_path=paths_cfg.get("raw_zip_path"),
        raw_dir=paths_cfg.get("raw_data_dir", "data/raw"),
        member_name=paths_cfg.get("raw_hour_filename", DEFAULT_ZIP_MEMBER),
        date_col=data_cfg.get("date_col", "dteday"),
        hour_col=data_cfg.get("hour_col", "hr"),
        timestamp_col=data_cfg.get("timestamp_col", "timestamp"),
    )
