"""Tests for data ingestion, validation, and chronological splitting."""

from __future__ import annotations

import builtins
import io
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import pytest

from src.data.load_data import construct_hourly_timestamp, load_hourly_data_from_zip
from src.data.split_data import (
    save_splits_parquet,
    split_chronological,
    summarize_splits,
)
from src.data.validate_data import EXPECTED_RAW_COLUMNS, validate_hourly_data


def _make_synthetic_hourly_df(
    start: str = "2024-01-01 00:00:00",
    periods: int = 24 * 70,
    drop_indices: tuple[int, ...] = (),
) -> pd.DataFrame:
    """Create a synthetic DataFrame matching the 17 UCI Bike Sharing columns."""
    timestamps = pd.date_range(start=start, periods=periods, freq="h")
    if drop_indices:
        keep_mask = np.ones(len(timestamps), dtype=bool)
        keep_mask[list(drop_indices)] = False
        timestamps = timestamps[keep_mask]

    n = len(timestamps)
    df = pd.DataFrame(
        {
            "instant": np.arange(1, n + 1),
            "dteday": timestamps.strftime("%Y-%m-%d"),
            "season": np.ones(n, dtype=int),
            "yr": np.zeros(n, dtype=int),
            "mnth": timestamps.month,
            "hr": timestamps.hour,
            "holiday": np.zeros(n, dtype=int),
            "weekday": timestamps.weekday,
            "workingday": (timestamps.weekday < 5).astype(int),
            "weathersit": np.ones(n, dtype=int),
            "temp": np.full(n, 0.4),
            "atemp": np.full(n, 0.4),
            "hum": np.full(n, 0.5),
            "windspeed": np.full(n, 0.1),
            "casual": np.arange(n, dtype=int) % 15,
            "registered": np.arange(n, dtype=int) % 50 + 5,
            "cnt": np.arange(n, dtype=int) + 10,
        }
    )
    return df


def test_timestamp_construction_and_zip_loading(tmp_path: Path) -> None:
    """1. Verify timestamp construction and chronological sorting directly from ZIP."""
    raw_df = _make_synthetic_hourly_df(periods=6)
    shuffled_df = raw_df.iloc[[4, 0, 5, 2, 1, 3]].reset_index(drop=True)

    zip_path = tmp_path / "synthetic_bike.zip"
    csv_bytes = shuffled_df.to_csv(index=False).encode("utf-8")
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("hour.csv", csv_bytes)

    loaded = load_hourly_data_from_zip(zip_path=zip_path)

    assert list(EXPECTED_RAW_COLUMNS) == [
        c for c in loaded.columns if c != "timestamp"
    ]
    assert "timestamp" in loaded.columns
    assert pd.api.types.is_datetime64_any_dtype(loaded["timestamp"])
    assert loaded["timestamp"].is_monotonic_increasing
    assert loaded["timestamp"].iloc[0] == pd.Timestamp("2024-01-01 00:00:00")
    assert loaded["timestamp"].iloc[-1] == pd.Timestamp("2024-01-01 05:00:00")
    assert loaded["cnt"].tolist() == raw_df["cnt"].tolist()


def test_duplicate_timestamp_detection() -> None:
    """2. Verify duplicate timestamps are detected and flagged."""
    df = construct_hourly_timestamp(_make_synthetic_hourly_df(periods=10))
    dup_row = df.iloc[[3]].copy()
    df_with_dup = pd.concat([df, dup_row], ignore_index=True).sort_values("timestamp")

    report = validate_hourly_data(df_with_dup, raise_on_error=False)

    assert not report.is_valid
    assert report.duplicate_timestamp_count == 1
    assert "2024-01-01 03:00:00" in report.duplicate_timestamps


def test_missing_hour_detection_preserves_gaps() -> None:
    """3 & 8. Verify missing hours are detected and never filled with zero."""
    # Drop hours 5 and 30 from a 48-hour range
    raw_df = _make_synthetic_hourly_df(periods=48, drop_indices=(5, 30))
    df = construct_hourly_timestamp(raw_df)

    report = validate_hourly_data(df, raise_on_error=False)

    assert report.is_valid
    assert report.row_count == 46
    assert report.expected_hourly_count == 48
    assert report.missing_hour_count == 2
    assert report.missing_hour_dates == {"2024-01-01": 1, "2024-01-02": 1}
    assert "2024-01-01 05:00:00" in report.missing_hour_timestamps
    assert "2024-01-02 06:00:00" in report.missing_hour_timestamps
    # Confirm missing timestamps were NOT inserted with cnt == 0
    assert pd.Timestamp("2024-01-01 05:00:00") not in set(df["timestamp"])
    assert (df["cnt"] == 0).sum() == 0


def test_missing_csv_cell_detection() -> None:
    """4. Verify missing cells in existing CSV rows are accurately counted."""
    df = construct_hourly_timestamp(_make_synthetic_hourly_df(periods=12))
    df.loc[2, "temp"] = np.nan
    df.loc[7, "cnt"] = np.nan
    df.loc[8, "hum"] = np.nan

    report = validate_hourly_data(df, raise_on_error=False)

    assert report.missing_cell_count == 3
    assert report.missing_cells_by_column == {"temp": 1, "hum": 1, "cnt": 1}


def test_chronological_splitting_boundaries_no_overlap_no_shuffle() -> None:
    """5, 6, 7, 8. Verify exact 28/28 chronological split, order, and preserved gaps."""
    # 70 days = 14 train days + 28 validation days + 28 test days
    # Drop one hour inside validation (day 20, hr 4 -> index 20*24 + 4)
    # and one hour inside test (day 50, hr 11 -> index 50*24 + 11)
    val_gap_idx = 20 * 24 + 4
    test_gap_idx = 50 * 24 + 11
    df = construct_hourly_timestamp(
        _make_synthetic_hourly_df(
            start="2024-01-01 00:00:00",
            periods=24 * 70,
            drop_indices=(val_gap_idx, test_gap_idx),
        )
    )

    splits = split_chronological(df, validation_days=28, test_days=28)

    assert len(splits.train) == 14 * 24
    assert len(splits.validation) == 28 * 24 - 1
    assert len(splits.test) == 28 * 24 - 1

    # No overlap and strict chronological ordering
    assert splits.train["timestamp"].max() < splits.validation["timestamp"].min()
    assert splits.validation["timestamp"].max() < splits.test["timestamp"].min()
    assert splits.train["timestamp"].is_monotonic_increasing
    assert splits.validation["timestamp"].is_monotonic_increasing
    assert splits.test["timestamp"].is_monotonic_increasing

    # No shuffling: instant IDs stay strictly increasing across and within splits
    assert splits.train["instant"].is_monotonic_increasing
    assert splits.validation["instant"].is_monotonic_increasing
    assert splits.test["instant"].is_monotonic_increasing

    # Check boundaries
    assert splits.boundaries == {
        "train_start": "2024-01-01",
        "train_end": "2024-01-14",
        "validation_start": "2024-01-15",
        "validation_end": "2024-02-11",
        "test_start": "2024-02-12",
        "test_end": "2024-03-10",
    }

    # Gaps are preserved (not filled with 0)
    summaries = {item["split"]: item for item in summarize_splits(splits)}
    assert summaries["Training"]["missing_hour_count"] == 0
    assert summaries["Validation"]["missing_hour_count"] == 1
    assert summaries["Test"]["missing_hour_count"] == 1


def test_missing_parquet_engine_raises_explicit_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify missing Parquet dependencies fail loudly instead of switching formats."""
    df = construct_hourly_timestamp(_make_synthetic_hourly_df(periods=24 * 60))
    splits = split_chronological(df, validation_days=28, test_days=28)

    monkeypatch.setattr(
        "src.data.split_data.importlib.util.find_spec",
        lambda name: None,
    )

    with pytest.raises(ImportError, match="pyarrow"):
        save_splits_parquet(splits, output_dir=tmp_path)


def test_real_dataset_regression_if_present() -> None:
    """Regression check against the audited UCI Bike Sharing dataset ZIP."""
    zip_path = Path("data/raw/bike+sharing+dataset.zip")
    if not zip_path.exists():
        pytest.skip("UCI dataset ZIP not present in data/raw/")

    df = load_hourly_data_from_zip(zip_path=zip_path)
    report = validate_hourly_data(df, raise_on_error=True)

    assert report.row_count == 17379
    assert report.original_column_count == 17
    assert report.date_start == "2011-01-01"
    assert report.date_end == "2012-12-31"
    assert report.duplicate_timestamp_count == 0
    assert report.missing_cell_count == 0
    assert report.missing_hour_count == 165

    splits = split_chronological(df, validation_days=28, test_days=28)
    summaries = {item["split"]: item for item in summarize_splits(splits)}

    assert summaries["Training"]["row_count"] == 16039
    assert summaries["Training"]["date_start"] == "2011-01-01"
    assert summaries["Training"]["date_end"] == "2012-11-05"

    assert summaries["Validation"]["row_count"] == 670
    assert summaries["Validation"]["date_start"] == "2012-11-06"
    assert summaries["Validation"]["date_end"] == "2012-12-03"
    assert summaries["Validation"]["missing_hour_count"] == 2

    assert summaries["Test"]["row_count"] == 670
    assert summaries["Test"]["date_start"] == "2012-12-04"
    assert summaries["Test"]["date_end"] == "2012-12-31"
    assert summaries["Test"]["missing_hour_count"] == 2
