"""Unit tests for LightGBM forecasting, validation-only tuning, and persistence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.feature_pipeline import (
    FORBIDDEN_PREDICTOR_COLUMNS,
    build_supervised_dataset,
    get_predictor_columns,
)
from src.models.lightgbm_model import (
    LightGBMForecaster,
    attach_actuals_for_evaluation,
    build_model_comparison_table,
    tune_lightgbm_on_validation,
    verify_split_leakage_safety,
)


def _make_synthetic_raw(days: int = 45, start: str = "2024-01-01 00:00:00") -> pd.DataFrame:
    """Build deterministic hourly bike demand data for LightGBM tests."""
    ts = pd.date_range(start=start, periods=days * 24, freq="h")
    n = len(ts)
    hour = ts.hour.to_numpy(dtype=float)
    is_weekend = (ts.dayofweek >= 5).astype(int)
    # Clear diurnal + weekend signal
    cnt = (
        40.0
        + 15.0 * np.sin((hour - 6.0) / 24.0 * 2.0 * np.pi)
        + 80.0 * ((hour >= 7) & (hour <= 9)).astype(float)
        + 100.0 * ((hour >= 17) & (hour <= 19)).astype(float)
        - 25.0 * is_weekend
    )
    cnt = np.maximum(cnt, 5.0)
    return pd.DataFrame(
        {
            "instant": np.arange(1, n + 1),
            "dteday": ts.strftime("%Y-%m-%d"),
            "timestamp": ts,
            "season": np.ones(n, dtype=int),
            "yr": np.zeros(n, dtype=int),
            "mnth": ts.month,
            "hr": ts.hour,
            "holiday": np.zeros(n, dtype=int),
            "weekday": ts.weekday,
            "workingday": (1 - is_weekend),
            "weathersit": np.ones(n, dtype=int),
            "temp": np.full(n, 0.4),
            "atemp": np.full(n, 0.4),
            "hum": np.full(n, 0.5),
            "windspeed": np.full(n, 0.1),
            "casual": np.full(n, 5.0),
            "registered": cnt - 5.0,
            "cnt": cnt,
        }
    )


def _build_synthetic_feature_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build synthetic train, validation, and test feature DataFrames."""
    raw = _make_synthetic_raw(days=45)
    train_raw = raw.iloc[: 30 * 24].copy()
    val_raw = raw.iloc[30 * 24 : 38 * 24].copy()
    test_raw = raw.iloc[38 * 24 :].copy()

    train_origins = pd.date_range("2024-01-02", "2024-01-30", freq="D")
    val_origins = pd.date_range("2024-01-31", "2024-02-07", freq="D")
    test_origins = pd.date_range("2024-02-08", "2024-02-14", freq="D")

    train_feat = build_supervised_dataset(train_raw, train_origins, label_df=train_raw)
    val_feat = build_supervised_dataset(
        pd.concat([train_raw, val_raw], ignore_index=True),
        val_origins,
        label_df=val_raw,
    )
    test_feat = build_supervised_dataset(raw, test_origins, label_df=test_raw)
    return train_feat, val_feat, test_feat


def test_initialization_and_forbidden_columns_rejected() -> None:
    """1 & 5. Verify model initialization and rejection of leakage columns."""
    model = LightGBMForecaster(
        n_estimators=50, learning_rate=0.05, num_leaves=15, random_state=42
    )
    cfg = model.get_model_config()
    assert cfg["model_name"] == "lightgbm"
    assert cfg["is_fitted"] is False
    assert cfg["feature_columns"] == get_predictor_columns()
    for forbidden in FORBIDDEN_PREDICTOR_COLUMNS:
        assert forbidden not in cfg["feature_columns"]

    with pytest.raises(ValueError, match="Forbidden leakage columns"):
        LightGBMForecaster(feature_columns=get_predictor_columns() + ["cnt"])
    with pytest.raises(ValueError, match="Forbidden leakage columns"):
        LightGBMForecaster(feature_columns=get_predictor_columns() + ["casual"])
    with pytest.raises(ValueError, match="Forbidden leakage columns"):
        LightGBMForecaster(feature_columns=get_predictor_columns() + ["registered"])


def test_fit_predict_shape_reproducibility_and_missing_features() -> None:
    """2, 3, 4, 6. Verify fitting with missing labels/features, 24h output, reproducibility."""
    train_feat, val_feat, _ = _build_synthetic_feature_splits()

    # Deliberately introduce missing target labels (excluded from fit) and missing lag features (NaN kept)
    train_mod = train_feat.copy()
    train_mod.loc[0:5, "cnt"] = np.nan
    val_mod = val_feat.copy()
    val_mod.loc[0:3, "lag_168"] = np.nan
    val_mod.loc[0:3, "rolling_mean_28d_same_hour"] = np.nan

    m1 = LightGBMForecaster(n_estimators=40, num_leaves=15, random_state=42).fit(train_mod)
    m2 = LightGBMForecaster(n_estimators=40, num_leaves=15, random_state=42).fit(train_mod)

    assert m1.train_sample_count_ == len(train_mod) - 6
    assert m1.excluded_missing_label_count_ == 6

    one_origin_feat = val_mod.iloc[:24].drop(columns=["cnt"])
    preds_1 = m1.predict_from_features(one_origin_feat)
    preds_2 = m2.predict_from_features(one_origin_feat)

    assert len(preds_1) == 24
    assert "actual" not in preds_1.columns
    assert preds_1["prediction_available"].all()
    pd.testing.assert_frame_equal(preds_1, preds_2)

    # Also verify origin-based predict(history_df, forecast_origin) returns 24 rows
    raw = _make_synthetic_raw(days=35)
    origin_preds = m1.predict(raw, pd.Timestamp("2024-01-31 00:00:00"))
    assert len(origin_preds) == 24
    assert "actual" not in origin_preds.columns


def test_validation_only_tuning_and_test_isolation() -> None:
    """7 & 8. Verify tuning selects lowest validation MAE and ignores test data."""
    train_feat, val_feat, _ = _build_synthetic_feature_splits()

    configs = [
        {"name": "A", "n_estimators": 10, "learning_rate": 0.01, "num_leaves": 4, "min_child_samples": 30},
        {"name": "B", "n_estimators": 80, "learning_rate": 0.08, "num_leaves": 15, "min_child_samples": 10},
        {"name": "C", "n_estimators": 30, "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 20},
    ]

    tuning_df, selected_cfg, best_model, val_forecasts, val_metrics = (
        tune_lightgbm_on_validation(
            train_features_df=train_feat,
            val_features_df=val_feat,
            tuning_configs=configs,
            random_state=42,
        )
    )

    assert len(tuning_df) == 3
    assert tuning_df["selected"].sum() == 1
    selected_row = tuning_df.loc[tuning_df["selected"]].iloc[0]
    assert selected_row["mae"] == tuning_df["mae"].min()
    assert selected_cfg["name"] == selected_row["config_name"]
    assert val_metrics["split"] == "validation"
    assert len(val_forecasts) == len(val_feat)

    # Confirm tuning function signature does not accept test data
    import inspect

    sig_params = inspect.signature(tune_lightgbm_on_validation).parameters
    assert "test_features_df" not in sig_params
    assert best_model.get_model_config()["is_fitted"] is True


def test_model_comparison_requires_identical_timestamps() -> None:
    """9. Verify comparison checks identical timestamps and actuals."""
    _, val_feat, _ = _build_synthetic_feature_splits()
    train_feat, _, _ = _build_synthetic_feature_splits()

    model = LightGBMForecaster(n_estimators=30, num_leaves=15, random_state=42).fit(train_feat)
    preds = attach_actuals_for_evaluation(
        model.predict_from_features(val_feat),
        val_feat[["target_timestamp", "cnt"]],
    )
    metrics_a = {"mae": 10.0, "rmse": 15.0, "peak_hour_mae": 12.0, "peak_hour_evaluable_count": 24, "prediction_coverage": 1.0, "evaluation_coverage": 1.0, "runtime_seconds": 0.1, "evaluable_count": len(preds), "total_forecast_count": len(preds)}
    metrics_b = dict(metrics_a, mae=12.0)

    comp = build_model_comparison_table([("seasonal_naive", preds, metrics_b), ("lightgbm", preds, metrics_a)])
    assert len(comp) == 2
    assert list(comp["model"]) == ["seasonal_naive", "lightgbm"]

    # Mismatched timestamps must raise ValueError
    shifted = preds.iloc[1:].reset_index(drop=True)
    with pytest.raises(ValueError, match="do not match"):
        build_model_comparison_table([("seasonal_naive", preds, metrics_b), ("lightgbm", shifted, metrics_a)])


def test_save_load_consistency_and_pred_contrib_ready(tmp_path: Path) -> None:
    """10. Verify joblib save/load consistency and native pred_contrib support."""
    train_feat, val_feat, _ = _build_synthetic_feature_splits()
    model = LightGBMForecaster(n_estimators=40, num_leaves=15, random_state=42).fit(train_feat)

    model_path = tmp_path / "lgb.joblib"
    cfg_path = tmp_path / "lgb_cfg.json"
    model.save(model_path=model_path, config_path=cfg_path)
    assert model_path.exists() and cfg_path.exists()

    loaded = LightGBMForecaster.load(model_path)
    assert loaded.get_model_config()["feature_columns"] == model.get_model_config()["feature_columns"]

    preds_orig = model.predict_from_features(val_feat)
    preds_loaded = loaded.predict_from_features(val_feat)
    pd.testing.assert_frame_equal(preds_orig, preds_loaded)

    # Native TreeSHAP contributions should have shape (N, F + 1) and sum to prediction
    contrib = loaded.predict_contributions(val_feat)
    assert contrib.shape == (len(val_feat), len(loaded.feature_names_in_) + 1)
    np.testing.assert_allclose(
        contrib.sum(axis=1),
        preds_loaded["prediction"].to_numpy(),
        rtol=1e-6,
        atol=1e-6,
    )


def test_verify_split_leakage_safety_catches_overlap() -> None:
    """Verify split leakage guard rejects overlapping train and validation origins."""
    train_feat, val_feat, test_feat = _build_synthetic_feature_splits()
    verify_split_leakage_safety(train_feat, val_feat, test_feat)

    overlapping_val = pd.concat([train_feat.iloc[-24:], val_feat], ignore_index=True)
    with pytest.raises(ValueError, match="overlap validation"):
        verify_split_leakage_safety(train_feat, overlapping_val, test_feat)
