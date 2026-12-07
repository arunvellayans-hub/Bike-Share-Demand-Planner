"""Tests for origin-aware feature engineering and leakage prevention."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.validate_data import validate_hourly_data
from src.features.calendar_features import (
    CALENDAR_FEATURE_COLUMNS,
    extract_calendar_reference,
    generate_calendar_features,
)
from src.features.feature_pipeline import (
    FORBIDDEN_PREDICTOR_COLUMNS,
    build_horizon_timestamps,
    build_supervised_dataset,
    generate_features_for_origin,
    get_predictor_columns,
    validate_feature_leakage,
)
from src.features.lag_features import compute_historical_demand_features


def _make_hourly_history(
    start: str = "2024-01-01 00:00:00",
    days: int = 35,
    drop_timestamps: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Create a deterministic synthetic hourly dataset with known cnt values."""
    ts = pd.date_range(start=start, periods=days * 24, freq="h")
    drop_set = {pd.Timestamp(item) for item in drop_timestamps}
    if drop_set:
        ts = pd.DatetimeIndex([t for t in ts if t not in drop_set])

    n = len(ts)
    day_index = (ts.normalize() - pd.Timestamp(start).normalize()).days
    # Deterministic non-zero cnt formula: 100 + 10 * day_index + hour
    cnt = 100 + 10 * day_index + ts.hour

    # Mark 2024-01-15 (Monday) as a holiday for calendar lookup tests
    is_holiday = (ts.normalize() == pd.Timestamp("2024-01-15")).astype(int)
    is_weekend = (ts.dayofweek >= 5).astype(int)
    workingday = ((is_weekend == 0) & (is_holiday == 0)).astype(int)

    return pd.DataFrame(
        {
            "instant": np.arange(1, n + 1),
            "dteday": ts.strftime("%Y-%m-%d"),
            "timestamp": ts,
            "season": np.ones(n, dtype=int),
            "yr": np.zeros(n, dtype=int),
            "mnth": ts.month,
            "hr": ts.hour,
            "holiday": is_holiday,
            "weekday": ts.weekday,
            "workingday": workingday,
            "weathersit": np.ones(n, dtype=int),
            "temp": np.full(n, 0.35),
            "atemp": np.full(n, 0.35),
            "hum": np.full(n, 0.55),
            "windspeed": np.full(n, 0.15),
            "casual": np.full(n, 10),
            "registered": cnt - 10,
            "cnt": cnt,
        }
    )


def test_calendar_feature_correctness() -> None:
    """1. Verify calendar feature values, weekend/holiday/workingday, and season."""
    df = _make_hourly_history(start="2024-01-01 00:00:00", days=20)
    cal_ref = extract_calendar_reference(df)

    # 2024-01-13 is Saturday, 2024-01-15 is Monday marked holiday
    targets = pd.DatetimeIndex(
        [
            "2024-01-13 08:00:00",
            "2024-01-15 17:00:00",
            "2024-01-16 23:00:00",
        ]
    )
    cal = generate_calendar_features(targets, calendar_reference=cal_ref)

    assert list(CALENDAR_FEATURE_COLUMNS) == [
        c for c in cal.columns if c != "target_timestamp"
    ]
    # Saturday 2024-01-13 08:00
    assert cal.loc[0, "hour"] == 8
    assert cal.loc[0, "day_of_week"] == 5
    assert cal.loc[0, "day_of_month"] == 13
    assert cal.loc[0, "month"] == 1
    assert cal.loc[0, "is_weekend"] == 1
    assert cal.loc[0, "is_holiday"] == 0
    assert cal.loc[0, "is_workingday"] == 0
    assert cal.loc[0, "season"] == 1

    # Holiday Monday 2024-01-15 17:00
    assert cal.loc[1, "day_of_week"] == 0
    assert cal.loc[1, "is_weekend"] == 0
    assert cal.loc[1, "is_holiday"] == 1
    assert cal.loc[1, "is_workingday"] == 0

    # Normal Tuesday 2024-01-16 23:00
    assert cal.loc[2, "hour"] == 23
    assert cal.loc[2, "day_of_week"] == 1
    assert cal.loc[2, "is_weekend"] == 0
    assert cal.loc[2, "is_holiday"] == 0
    assert cal.loc[2, "is_workingday"] == 1


def test_horizon_generation_and_24_rows_per_origin() -> None:
    """2 & 9. Verify 24 hourly timestamps and exactly 24 feature rows per origin."""
    df = _make_hourly_history(days=30)
    origin = pd.Timestamp("2024-01-20 00:00:00")
    horizon = build_horizon_timestamps(origin)

    assert len(horizon) == 24
    assert horizon[0] == origin
    assert horizon[-1] == pd.Timestamp("2024-01-20 23:00:00")

    features = generate_features_for_origin(
        history_df=df,
        forecast_origin=origin,
        target_timestamps=horizon,
    )
    assert len(features) == 24
    assert (features["forecast_origin"] == origin).all()
    assert features["target_timestamp"].tolist() == list(horizon)
    assert features["target_hour"].tolist() == list(range(24))


def test_lag_24_48_168_and_rolling_stats_correctness() -> None:
    """3 & 4. Verify exact lag_24, lag_48, lag_168, and 7d/28d rolling mean/std."""
    df = _make_hourly_history(start="2024-01-01 00:00:00", days=35)
    # Origin is day 30 (2024-01-31 00:00:00 -> day_index == 30)
    origin = pd.Timestamp("2024-01-31 00:00:00")
    features = generate_features_for_origin(history_df=df, forecast_origin=origin)

    # Check target hour 5 (day_index=30):
    # day_index=29 -> 100 + 290 + 5 = 395
    # day_index=28 -> 385
    # day_index=23 -> 335
    row = features.loc[features["target_hour"] == 5].iloc[0]
    assert row["lag_24"] == pytest.approx(395.0)
    assert row["lag_48"] == pytest.approx(385.0)
    assert row["lag_168"] == pytest.approx(335.0)

    # Preceding 7 days: day_index 23..29 -> values [335, 345, 355, 365, 375, 385, 395]
    last_7 = np.array([335, 345, 355, 365, 375, 385, 395], dtype=float)
    assert row["rolling_mean_7d_same_hour"] == pytest.approx(last_7.mean())
    assert row["rolling_std_7d_same_hour"] == pytest.approx(last_7.std(ddof=1))

    # Preceding 28 days: day_index 2..29
    last_28 = np.array([100 + 10 * d + 5 for d in range(2, 30)], dtype=float)
    assert row["rolling_mean_28d_same_hour"] == pytest.approx(last_28.mean())


def test_no_same_day_or_future_observations_and_perturbation_invariance() -> None:
    """5 & 6 + perturbation test: changing forecast-day & future cnt must not change features."""
    df = _make_hourly_history(start="2024-01-01 00:00:00", days=35)
    origin = pd.Timestamp("2024-01-25 00:00:00")

    baseline_features = generate_features_for_origin(
        history_df=df, forecast_origin=origin
    )

    # Deliberately corrupt all observations on forecast date (same-day) and after
    df_perturbed = df.copy()
    future_or_same_day_mask = df_perturbed["timestamp"] >= origin
    df_perturbed.loc[future_or_same_day_mask, "cnt"] = 999999
    df_perturbed.loc[future_or_same_day_mask, "casual"] = 888888
    df_perturbed.loc[future_or_same_day_mask, "registered"] = 111111
    for weather_col in ("weathersit", "temp", "atemp", "hum", "windspeed"):
        df_perturbed.loc[:, weather_col] = -99.0

    perturbed_features = generate_features_for_origin(
        history_df=df_perturbed, forecast_origin=origin
    )

    pd.testing.assert_frame_equal(baseline_features, perturbed_features)

    # Also verify leakage audit passes
    audit = validate_feature_leakage(baseline_features, df_perturbed)
    assert audit["leakage_free"] is True
    assert pd.Timestamp(audit["max_source_timestamp"]) < origin


def test_invalid_min_periods_raises_value_error() -> None:
    """Guard against ddof=1 divide-by-zero when min_periods_7d_std < 2."""
    df = _make_hourly_history(start="2024-01-01 00:00:00", days=10)
    origin = pd.Timestamp("2024-01-09 00:00:00")
    targets = build_horizon_timestamps(origin)

    with pytest.raises(ValueError, match="min_periods_7d_std must be >= 2"):
        compute_historical_demand_features(
            history=df,
            forecast_origin=origin,
            target_timestamps=targets,
            min_periods_7d_std=1,
        )


def test_missing_historical_timestamps_not_treated_as_zero() -> None:
    """7. Verify missing historical hours produce NaN and never get counted as 0."""
    # Drop 2024-01-29 10:00 (lag_24 for origin 2024-01-30) and 2024-01-25 10:00 (inside 7d window)
    df = _make_hourly_history(
        start="2024-01-01 00:00:00",
        days=32,
        drop_timestamps=("2024-01-29 10:00:00", "2024-01-25 10:00:00"),
    )
    origin = pd.Timestamp("2024-01-30 00:00:00")
    features = generate_features_for_origin(history_df=df, forecast_origin=origin)

    row_10 = features.loc[features["target_hour"] == 10].iloc[0]
    assert np.isnan(row_10["lag_24"])

    # Available days at hour 10 in preceding 7 days (Jan 23..29 excluding Jan 25 and Jan 29)
    # day_index: Jan 23=22, Jan 24=23, Jan 26=25, Jan 27=26, Jan 28=27 -> 5 available days
    available_vals = np.array([100 + 10 * d + 10 for d in (22, 23, 25, 26, 27)], dtype=float)
    assert row_10["rolling_mean_7d_same_hour"] == pytest.approx(available_vals.mean())
    assert row_10["rolling_std_7d_same_hour"] == pytest.approx(available_vals.std(ddof=1))

    # Also verify minimum-history threshold returns NaN when fewer than min_periods exist
    short_df = _make_hourly_history(start="2024-01-01 00:00:00", days=4)
    early_origin = pd.Timestamp("2024-01-03 00:00:00")  # only 2 prior days
    early_features = generate_features_for_origin(
        history_df=short_df, forecast_origin=early_origin
    )
    assert early_features["rolling_mean_7d_same_hour"].isna().all()
    assert early_features["rolling_mean_28d_same_hour"].isna().all()
    # 2 prior days meets min_periods=2 for std
    assert early_features["rolling_std_7d_same_hour"].notna().all()


def test_target_columns_excluded_and_labels_joined_after_generation() -> None:
    """8 & 10. Verify cnt/casual/registered/weather excluded from predictors & labels joined last."""
    predictor_cols = get_predictor_columns()
    for forbidden in FORBIDDEN_PREDICTOR_COLUMNS:
        assert forbidden not in predictor_cols

    # Drop one target hour on the label day to ensure missing labels remain NaN
    df = _make_hourly_history(
        start="2024-01-01 00:00:00",
        days=15,
        drop_timestamps=("2024-01-12 03:00:00",),
    )
    origins = [pd.Timestamp("2024-01-12 00:00:00"), pd.Timestamp("2024-01-13 00:00:00")]

    # Generate features WITHOUT label_df first
    features_only = build_supervised_dataset(
        history_df=df, origins=origins, label_df=None
    )
    assert "cnt" not in features_only.columns
    for forbidden in FORBIDDEN_PREDICTOR_COLUMNS:
        assert forbidden not in features_only.columns

    # Now build supervised dataset WITH label_df and confirm predictor columns are identical
    supervised = build_supervised_dataset(
        history_df=df, origins=origins, label_df=df
    )
    pd.testing.assert_frame_equal(
        features_only, supervised.drop(columns=["cnt"])
    )

    # Missing target timestamp 2024-01-12 03:00:00 has NaN label, not 0
    missing_label_row = supervised.loc[
        supervised["target_timestamp"] == pd.Timestamp("2024-01-12 03:00:00")
    ].iloc[0]
    assert np.isnan(missing_label_row["cnt"])


def test_reproducibility_and_leakage_validator_catches_tampering() -> None:
    """11. Verify deterministic reproducibility and leakage validator enforcement."""
    df = _make_hourly_history(start="2024-01-01 00:00:00", days=20)
    origins = [pd.Timestamp("2024-01-15 00:00:00"), pd.Timestamp("2024-01-16 00:00:00")]

    run_1 = build_supervised_dataset(history_df=df, origins=origins, label_df=df)
    run_2 = build_supervised_dataset(history_df=df, origins=origins, label_df=df)
    pd.testing.assert_frame_equal(run_1, run_2)

    # Passing forbidden column as predictor must raise ValueError
    with pytest.raises(ValueError, match="Forbidden leakage columns"):
        validate_feature_leakage(
            features_df=run_1,
            history_df=df,
            predictor_cols=get_predictor_columns() + ["cnt"],
        )

    # Tampering with lag_24 to reflect same-day target must fail leakage check
    tampered = run_1.drop(columns=["cnt"]).copy()
    tampered.loc[0, "lag_24"] = -123.0
    with pytest.raises(AssertionError):
        validate_feature_leakage(
            features_df=tampered,
            history_df=df,
            predictor_cols=get_predictor_columns(),
        )

    # Also verify direct compute_historical_demand_features rejects target < origin
    with pytest.raises(ValueError, match="must be >= forecast_origin"):
        compute_historical_demand_features(
            history=df,
            forecast_origin="2024-01-15 00:00:00",
            target_timestamps=[pd.Timestamp("2024-01-14 23:00:00")],
        )
