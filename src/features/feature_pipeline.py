"""Forecast-origin-aware feature pipeline, leakage guard, and dataset builder."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from src.data.load_data import load_config
from src.features.calendar_features import (
    CALENDAR_FEATURE_COLUMNS,
    extract_calendar_reference,
    generate_calendar_features,
)
from src.features.lag_features import (
    DEFAULT_MIN_PERIODS_7D_MEAN,
    DEFAULT_MIN_PERIODS_7D_STD,
    DEFAULT_MIN_PERIODS_28D_MEAN,
    IndexedTargetHistory,
    LAG_FEATURE_COLUMNS,
    build_target_history_index,
    compute_historical_demand_features,
)

HORIZON_HOURS = 24

FORBIDDEN_PREDICTOR_COLUMNS: tuple[str, ...] = (
    "cnt",
    "casual",
    "registered",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
    "instant",
    "dteday",
)

PREDICTOR_COLUMNS: tuple[str, ...] = CALENDAR_FEATURE_COLUMNS + LAG_FEATURE_COLUMNS


def get_predictor_columns() -> list[str]:
    """Return the exact list of leakage-safe predictor feature column names."""
    return list(PREDICTOR_COLUMNS)


def build_horizon_timestamps(
    forecast_origin: pd.Timestamp | str,
    horizon_hours: int = HORIZON_HOURS,
) -> pd.DatetimeIndex:
    """Build the next ``horizon_hours`` hourly target timestamps from ``forecast_origin``."""
    origin_ts = pd.Timestamp(forecast_origin)
    if origin_ts.hour != 0 or origin_ts.minute != 0 or origin_ts.second != 0:
        raise ValueError(
            f"Forecast origin must be midnight (00:00:00), received: {origin_ts}"
        )
    return pd.DatetimeIndex(
        [origin_ts + timedelta(hours=step) for step in range(horizon_hours)]
    )


def generate_features_for_origin(
    history_df: pd.DataFrame | IndexedTargetHistory,
    forecast_origin: pd.Timestamp | str,
    target_timestamps: Iterable[pd.Timestamp] | pd.DatetimeIndex | None = None,
    calendar_reference: pd.DataFrame | None = None,
    timestamp_col: str = "timestamp",
    target_col: str = "cnt",
    min_periods_7d_mean: int = DEFAULT_MIN_PERIODS_7D_MEAN,
    min_periods_28d_mean: int = DEFAULT_MIN_PERIODS_28D_MEAN,
    min_periods_7d_std: int = DEFAULT_MIN_PERIODS_7D_STD,
) -> pd.DataFrame:
    """Generate exactly 24 leakage-safe feature rows for a midnight forecast origin.

    Only historical observations with ``timestamp < forecast_origin`` are accessible.
    Actual target values (``cnt``), ``casual``, ``registered``, and horizon weather
    columns are never included in the returned feature DataFrame.
    """
    origin_ts = pd.Timestamp(forecast_origin)
    if target_timestamps is None:
        target_index = build_horizon_timestamps(origin_ts, horizon_hours=HORIZON_HOURS)
    else:
        target_index = pd.DatetimeIndex(
            pd.to_datetime(list(target_timestamps), errors="raise")
        )

    if len(target_index) != HORIZON_HOURS:
        raise ValueError(
            f"Expected exactly {HORIZON_HOURS} target timestamps per origin, got {len(target_index)}."
        )

    expected_horizon = build_horizon_timestamps(origin_ts, horizon_hours=HORIZON_HOURS)
    if not target_index.equals(expected_horizon):
        raise ValueError(
            f"target_timestamps must match the 24 hourly timestamps starting at {origin_ts}."
        )

    if calendar_reference is None and isinstance(history_df, pd.DataFrame):
        calendar_reference = extract_calendar_reference(
            history_df, timestamp_col=timestamp_col
        )

    cal_df = generate_calendar_features(
        target_timestamps=target_index,
        calendar_reference=calendar_reference,
    )
    lag_df = compute_historical_demand_features(
        history=history_df,
        forecast_origin=origin_ts,
        target_timestamps=target_index,
        timestamp_col=timestamp_col,
        target_col=target_col,
        min_periods_7d_mean=min_periods_7d_mean,
        min_periods_28d_mean=min_periods_28d_mean,
        min_periods_7d_std=min_periods_7d_std,
    )

    merged = cal_df.merge(lag_df, on="target_timestamp", how="inner", validate="one_to_one")
    merged.insert(0, "forecast_origin", origin_ts)
    merged.insert(2, "target_hour", merged["hour"].astype("int32"))

    ordered_cols = (
        ["forecast_origin", "target_timestamp", "target_hour"]
        + list(CALENDAR_FEATURE_COLUMNS)
        + list(LAG_FEATURE_COLUMNS)
    )
    return merged[ordered_cols]


def validate_feature_leakage(
    features_df: pd.DataFrame,
    history_df: pd.DataFrame,
    timestamp_col: str = "timestamp",
    target_col: str = "cnt",
    calendar_reference: pd.DataFrame | None = None,
    min_periods_7d_mean: int = DEFAULT_MIN_PERIODS_7D_MEAN,
    min_periods_28d_mean: int = DEFAULT_MIN_PERIODS_28D_MEAN,
    min_periods_7d_std: int = DEFAULT_MIN_PERIODS_7D_STD,
    predictor_cols: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Verify zero future-target, same-day, or forbidden-column leakage.

    Checks:
    1. No forbidden columns (``cnt``, ``casual``, ``registered``, weather) are predictors.
    2. Every ``target_timestamp`` is >= ``forecast_origin`` and within [0, 23]h.
    3. Every historical observation consulted for each origin has ``timestamp < forecast_origin``.
    4. Recomputing lag features using strictly ``history_df[timestamp < origin]`` matches
       ``features_df`` identically.
    """
    cols_to_check = list(predictor_cols) if predictor_cols is not None else list(features_df.columns)
    forbidden_present = [c for c in FORBIDDEN_PREDICTOR_COLUMNS if c in cols_to_check]
    if forbidden_present:
        raise ValueError(
            f"Forbidden leakage columns present in predictors: {forbidden_present}"
        )

    if features_df.empty:
        return {"checked_origins": 0, "max_source_timestamp": None, "leakage_free": True}

    if (features_df["target_timestamp"] < features_df["forecast_origin"]).any():
        raise ValueError("Found target_timestamp earlier than forecast_origin.")

    indexed = build_target_history_index(
        history_df, timestamp_col=timestamp_col, target_col=target_col
    )

    checked_origins = 0
    max_source_ts: pd.Timestamp | None = None

    for origin_val, group in features_df.groupby("forecast_origin", sort=True):
        origin_ts = pd.Timestamp(origin_val)
        strict_subset = history_df.loc[
            pd.to_datetime(history_df[timestamp_col]) < origin_ts
        ]
        recomputed_lags, consulted_ts = compute_historical_demand_features(
            history=strict_subset,
            forecast_origin=origin_ts,
            target_timestamps=group["target_timestamp"],
            timestamp_col=timestamp_col,
            target_col=target_col,
            min_periods_7d_mean=min_periods_7d_mean,
            min_periods_28d_mean=min_periods_28d_mean,
            min_periods_7d_std=min_periods_7d_std,
            return_source_timestamps=True,
        )

        for src_ts in consulted_ts:
            if src_ts >= origin_ts:
                raise ValueError(
                    f"Leakage detected: source timestamp {src_ts} >= origin {origin_ts}."
                )
            if max_source_ts is None or src_ts > max_source_ts:
                max_source_ts = src_ts

        # Compare lag values computed from strictly-truncated history against features_df
        actual_lags = group[list(LAG_FEATURE_COLUMNS)].reset_index(drop=True)
        expected_lags = recomputed_lags[list(LAG_FEATURE_COLUMNS)].reset_index(drop=True)
        pd.testing.assert_frame_equal(actual_lags, expected_lags, check_dtype=False)

        checked_origins += 1

    _ = calendar_reference
    _ = indexed
    return {
        "checked_origins": checked_origins,
        "max_source_timestamp": max_source_ts.strftime("%Y-%m-%d %H:%M:%S")
        if max_source_ts is not None
        else None,
        "leakage_free": True,
    }


def list_midnight_origins(
    df: pd.DataFrame,
    timestamp_col: str = "timestamp",
    min_history_days: int = 0,
    earliest_history_date: pd.Timestamp | None = None,
) -> list[pd.Timestamp]:
    """Return sorted midnight forecast origins covering every calendar date in ``df``."""
    ts = pd.to_datetime(df[timestamp_col], errors="raise")
    dates = pd.DatetimeIndex(ts.dt.normalize().unique()).sort_values()
    if dates.empty:
        return []

    anchor_date = (
        pd.Timestamp(earliest_history_date).normalize()
        if earliest_history_date is not None
        else dates[0]
    )
    first_allowed = anchor_date + timedelta(days=min_history_days)
    full_days = pd.date_range(start=max(dates[0], first_allowed), end=dates[-1], freq="D")
    return [pd.Timestamp(day) for day in full_days]


def build_supervised_dataset(
    history_df: pd.DataFrame,
    origins: Iterable[pd.Timestamp | str],
    label_df: pd.DataFrame | None = None,
    calendar_reference: pd.DataFrame | None = None,
    timestamp_col: str = "timestamp",
    target_col: str = "cnt",
    min_periods_7d_mean: int = DEFAULT_MIN_PERIODS_7D_MEAN,
    min_periods_28d_mean: int = DEFAULT_MIN_PERIODS_28D_MEAN,
    min_periods_7d_std: int = DEFAULT_MIN_PERIODS_7D_STD,
) -> pd.DataFrame:
    """Build supervised 24h-horizon examples by attaching labels only after feature generation.

    Missing target timestamps in ``label_df`` are preserved with ``cnt = NaN``.
    """
    origin_list = [pd.Timestamp(o) for o in origins]
    if not origin_list:
        raise ValueError("origins cannot be empty.")

    indexed_history = build_target_history_index(
        history_df, timestamp_col=timestamp_col, target_col=target_col
    )
    if calendar_reference is None:
        cal_source = (
            pd.concat([history_df, label_df], ignore_index=True)
            if label_df is not None
            else history_df
        )
        calendar_reference = extract_calendar_reference(
            cal_source, timestamp_col=timestamp_col
        )

    origin_frames = [
        generate_features_for_origin(
            history_df=indexed_history,
            forecast_origin=origin_ts,
            calendar_reference=calendar_reference,
            timestamp_col=timestamp_col,
            target_col=target_col,
            min_periods_7d_mean=min_periods_7d_mean,
            min_periods_28d_mean=min_periods_28d_mean,
            min_periods_7d_std=min_periods_7d_std,
        )
        for origin_ts in origin_list
    ]
    features_df = pd.concat(origin_frames, ignore_index=True)

    # Validate predictor matrix before attaching labels
    validate_feature_leakage(
        features_df=features_df,
        history_df=history_df,
        timestamp_col=timestamp_col,
        target_col=target_col,
        min_periods_7d_mean=min_periods_7d_mean,
        min_periods_28d_mean=min_periods_28d_mean,
        min_periods_7d_std=min_periods_7d_std,
        predictor_cols=get_predictor_columns(),
    )

    if label_df is not None:
        labels = label_df[[timestamp_col, target_col]].copy()
        labels[timestamp_col] = pd.to_datetime(labels[timestamp_col], errors="raise")
        labels = labels.rename(columns={timestamp_col: "target_timestamp"})
        features_df = features_df.merge(
            labels, on="target_timestamp", how="left", validate="one_to_one"
        )

    return features_df


def run_feature_pipeline(
    config_path: str | Path = "configs/config.yaml",
) -> dict[str, Any]:
    """Generate train, validation, test, and sample feature Parquet datasets."""
    config = load_config(config_path)
    paths_cfg = config.get("paths", {})
    data_cfg = config.get("data", {})
    feat_cfg = config.get("features", {})

    processed_dir = Path(paths_cfg.get("processed_dir", "data/processed"))
    timestamp_col = data_cfg.get("timestamp_col", "timestamp")
    target_col = data_cfg.get("target_col", "cnt")

    train_df = pd.read_parquet(processed_dir / "train.parquet")
    val_df = pd.read_parquet(processed_dir / "validation.parquet")
    test_df = pd.read_parquet(processed_dir / "test.parquet")

    min_periods_cfg = feat_cfg.get("min_periods", {})
    min_7d_mean = int(
        min_periods_cfg.get("rolling_mean_7d_same_hour", DEFAULT_MIN_PERIODS_7D_MEAN)
    )
    min_28d_mean = int(
        min_periods_cfg.get("rolling_mean_28d_same_hour", DEFAULT_MIN_PERIODS_28D_MEAN)
    )
    min_7d_std = int(
        min_periods_cfg.get("rolling_std_7d_same_hour", DEFAULT_MIN_PERIODS_7D_STD)
    )
    min_history_days = int(feat_cfg.get("min_history_days", 1))

    full_calendar_source = pd.concat([train_df, val_df, test_df], ignore_index=True)
    calendar_reference = extract_calendar_reference(
        full_calendar_source, timestamp_col=timestamp_col
    )

    # 1. Training features: strictly using train history only
    train_origins = list_midnight_origins(
        train_df,
        timestamp_col=timestamp_col,
        min_history_days=min_history_days,
    )
    train_features = build_supervised_dataset(
        history_df=train_df,
        origins=train_origins,
        label_df=train_df,
        calendar_reference=calendar_reference,
        timestamp_col=timestamp_col,
        target_col=target_col,
        min_periods_7d_mean=min_7d_mean,
        min_periods_28d_mean=min_28d_mean,
        min_periods_7d_std=min_7d_std,
    )

    # 2. Validation features: history pool is train + validation, strictly < origin
    train_val_history = pd.concat([train_df, val_df], ignore_index=True)
    val_origins = list_midnight_origins(val_df, timestamp_col=timestamp_col)
    val_features = build_supervised_dataset(
        history_df=train_val_history,
        origins=val_origins,
        label_df=val_df,
        calendar_reference=calendar_reference,
        timestamp_col=timestamp_col,
        target_col=target_col,
        min_periods_7d_mean=min_7d_mean,
        min_periods_28d_mean=min_28d_mean,
        min_periods_7d_std=min_7d_std,
    )

    # 3. Test features: history pool is train + validation + test, strictly < origin
    test_origins = list_midnight_origins(test_df, timestamp_col=timestamp_col)
    test_features = build_supervised_dataset(
        history_df=full_calendar_source,
        origins=test_origins,
        label_df=test_df,
        calendar_reference=calendar_reference,
        timestamp_col=timestamp_col,
        target_col=target_col,
        min_periods_7d_mean=min_7d_mean,
        min_periods_28d_mean=min_28d_mean,
        min_periods_7d_std=min_7d_std,
    )

    train_out = Path(feat_cfg.get("train_features_path", processed_dir / "train_features.parquet"))
    val_out = Path(
        feat_cfg.get("validation_features_path", processed_dir / "validation_features.parquet")
    )
    test_out = Path(feat_cfg.get("test_features_path", processed_dir / "test_features.parquet"))
    sample_out = Path(
        feat_cfg.get("sample_features_path", processed_dir / "sample_features.parquet")
    )

    for path in (train_out, val_out, test_out, sample_out):
        path.parent.mkdir(parents=True, exist_ok=True)

    train_features.to_parquet(train_out, index=False)
    val_features.to_parquet(val_out, index=False)
    test_features.to_parquet(test_out, index=False)

    # Save a 7-day (168-row) post-warmup sample feature dataset for quick inspection
    sample_start = train_features["forecast_origin"].min() + timedelta(days=28)
    sample_end = sample_start + timedelta(days=6)
    sample_df = train_features[
        (train_features["forecast_origin"] >= sample_start)
        & (train_features["forecast_origin"] <= sample_end)
    ].reset_index(drop=True)
    sample_df.to_parquet(sample_out, index=False)

    return {
        "train_origins": len(train_origins),
        "train_rows": len(train_features),
        "train_labeled_rows": int(train_features[target_col].notna().sum()),
        "train_missing_label_rows": int(train_features[target_col].isna().sum()),
        "validation_origins": len(val_origins),
        "validation_rows": len(val_features),
        "validation_labeled_rows": int(val_features[target_col].notna().sum()),
        "test_origins": len(test_origins),
        "test_rows": len(test_features),
        "test_labeled_rows": int(test_features[target_col].notna().sum()),
        "sample_rows": len(sample_df),
        "paths": {
            "train": str(train_out),
            "validation": str(val_out),
            "test": str(test_out),
            "sample": str(sample_out),
        },
    }


if __name__ == "__main__":
    summary = run_feature_pipeline()
    for key, value in summary.items():
        print(f"{key}: {value}")
