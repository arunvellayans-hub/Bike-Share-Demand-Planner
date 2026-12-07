"""Tests for independent metric verification, common-subset alignment, and frozen selection."""

from __future__ import annotations

from datetime import timedelta
import inspect
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytest
import yaml

from src.evaluation.model_selection import (
    align_common_evaluation_subset,
    compute_file_sha256,
    compute_percentage_improvement,
    evaluate_models_on_split,
    recalculate_metrics_from_forecasts,
    run_model_selection_pipeline,
    select_final_model_from_validation,
)
from src.models.lightgbm_model import LightGBMForecaster


def _make_forecast_df(
    preds: list[float],
    actuals: list[float],
    avail: list[bool] | None = None,
) -> pd.DataFrame:
    """Create a 2-day (or N-hour) synthetic forecast DataFrame with midnight origins."""
    n = len(preds)
    start = pd.Timestamp("2024-01-10 00:00:00")
    targets = [start + timedelta(hours=i) for i in range(n)]
    origins = [pd.Timestamp(t.strftime("%Y-%m-%d 00:00:00")) for t in targets]
    if avail is None:
        avail = [bool(np.isfinite(p)) for p in preds]
    return pd.DataFrame(
        {
            "forecast_origin": pd.Series(origins, dtype="datetime64[ns]"),
            "target_timestamp": pd.Series(targets, dtype="datetime64[ns]"),
            "actual": np.asarray(actuals, dtype="float64"),
            "prediction": np.asarray(preds, dtype="float64"),
            "prediction_available": np.asarray(avail, dtype=bool),
        }
    )


def test_common_subset_alignment_and_missing_predictions_handled() -> None:
    """1 & 9. Verify common subset excludes missing predictions and missing actuals."""
    actuals = [100.0, 200.0, 150.0, np.nan, 120.0, 180.0]
    m1 = _make_forecast_df([90.0, np.nan, 140.0, 50.0, 110.0, 170.0], actuals)
    m2 = _make_forecast_df([95.0, 195.0, 155.0, 60.0, 115.0, 175.0], actuals)
    m3 = _make_forecast_df([105.0, 210.0, 145.0, 55.0, np.nan, 185.0], actuals)

    excluded_df, common = align_common_evaluation_subset(
        {"seasonal_naive": m1, "lightgbm": m2, "holt_winters": m3}
    )

    # Indices 1 (m1 missing), 3 (actual missing), 4 (m3 missing) excluded -> 3 rows remain
    assert len(excluded_df) == 3
    for frame in common.values():
        assert len(frame) == 3
        assert frame["target_timestamp"].tolist() == [
            pd.Timestamp("2024-01-10 00:00:00"),
            pd.Timestamp("2024-01-10 02:00:00"),
            pd.Timestamp("2024-01-10 05:00:00"),
        ]
        assert frame["prediction_available"].all()
        assert frame["actual"].notna().all()

    # Mismatched origins/timestamps must raise
    bad_m2 = m2.copy()
    bad_m2.loc[0, "target_timestamp"] = bad_m2.loc[0, "target_timestamp"] + timedelta(hours=1)
    with pytest.raises(ValueError, match="do not match"):
        align_common_evaluation_subset({"m1": m1, "m2": bad_m2})


def test_independent_metric_recalculation() -> None:
    """2. Verify independent MAE, RMSE, peak-hour MAE, and coverage recalculation."""
    # Day 1: 4 hours -> top 3 actuals are 200, 150, 100
    actuals = [20.0, 200.0, 150.0, 100.0]
    preds = [10.0, 180.0, 140.0, 90.0]
    df = _make_forecast_df(preds, actuals)

    m = recalculate_metrics_from_forecasts(df, runtime_seconds=0.25, top_k_peak_hours=3)

    assert m["expected_forecast_count"] == 4
    assert m["available_prediction_count"] == 4
    assert m["available_actual_count"] == 4
    assert m["evaluable_count"] == 4
    assert m["prediction_coverage"] == 1.0
    assert m["evaluation_coverage"] == 1.0
    # Errors: 10, 20, 10, 10 -> MAE=12.5, RMSE=sqrt((100+400+100+100)/4)=sqrt(175)
    assert m["mae"] == pytest.approx(12.5)
    assert m["rmse"] == pytest.approx(np.sqrt(175.0))
    # Peak errors (200, 150, 100): 20, 10, 10 -> Peak MAE = 40/3
    assert m["peak_hour_mae"] == pytest.approx(40.0 / 3.0)
    assert m["runtime_seconds"] == pytest.approx(0.25)


def test_validation_only_selection_coverage_guard_and_test_isolation() -> None:
    """3 & 4. Verify validation-only selection, coverage guard, and test isolation."""
    # Model A has lowest MAE (10.0) but unacceptably low coverage (0.50);
    # Model B has 100% coverage and MAE 20.0 -> Model B must win!
    val_full = pd.DataFrame(
        [
            {
                "model": "low_cov_model",
                "mae": 10.0,
                "rmse": 12.0,
                "peak_hour_mae": 15.0,
                "prediction_coverage": 0.50,
                "evaluation_coverage": 0.50,
                "runtime_seconds": 0.1,
            },
            {
                "model": "lightgbm",
                "mae": 20.0,
                "rmse": 25.0,
                "peak_hour_mae": 30.0,
                "prediction_coverage": 1.00,
                "evaluation_coverage": 1.00,
                "runtime_seconds": 0.5,
            },
            {
                "model": "holt_winters",
                "mae": 25.0,
                "rmse": 30.0,
                "peak_hour_mae": 28.0,
                "prediction_coverage": 1.00,
                "evaluation_coverage": 1.00,
                "runtime_seconds": 100.0,
            },
        ]
    )
    val_common = pd.DataFrame(
        [
            {
                "model": "low_cov_model",
                "common_subset_count": 50,
                "common_mae": 10.0,
                "common_rmse": 12.0,
                "common_peak_hour_mae": 15.0,
            },
            {
                "model": "lightgbm",
                "common_subset_count": 50,
                "common_mae": 20.0,
                "common_rmse": 25.0,
                "common_peak_hour_mae": 30.0,
            },
            {
                "model": "holt_winters",
                "common_subset_count": 50,
                "common_mae": 25.0,
                "common_rmse": 30.0,
                "common_peak_hour_mae": 28.0,
            },
        ]
    )

    decision = select_final_model_from_validation(
        validation_full_df=val_full,
        validation_common_df=val_common,
        max_allowed_coverage_gap=0.05,
    )
    assert decision["selected_model"] == "lightgbm"

    # Signature must not accept test data or test metrics
    sig_params = inspect.signature(select_final_model_from_validation).parameters
    assert not any("test" in p.lower() for p in sig_params)


def test_selection_json_hash_reload_and_reproducibility(tmp_path: Path) -> None:
    """5, 6, 7, 8. Verify frozen selection.json, SHA-256 hash, artifact reload, and repeatability."""
    selection_path = Path("artifacts/metrics/selection.json")
    if not selection_path.exists():
        pytest.skip("Run model_selection pipeline first to verify frozen project artifacts.")

    # Read frozen selection.json read-only and verify its fields & SHA-256 invariant
    sel_frozen_bytes = selection_path.read_bytes()
    sel_1 = json.loads(sel_frozen_bytes.decode("utf-8"))
    for required_key in (
        "selected_model",
        "selection_timestamp",
        "selection_criteria",
        "validation_metrics",
        "common_subset_sample_count",
        "selected_model_configuration",
        "model_artifact_path",
        "model_artifact_hash",
        "feature_list",
        "evaluation_protocol_version",
    ):
        assert required_key in sel_1

    assert sel_1["selected_model"] == "lightgbm"
    assert sel_1["common_subset_sample_count"] == 656
    assert sel_1["frozen_before_test_reporting"] is True

    # Verify SHA-256 hash matches disk file
    expected_hash = f"sha256:{compute_file_sha256(sel_1['model_artifact_path'])}"
    assert sel_1["model_artifact_hash"] == expected_hash

    # Reload model and confirm exact reproduction of saved test predictions
    loaded = LightGBMForecaster.load(sel_1["model_artifact_path"])
    assert loaded.feature_names_in_ == sel_1["feature_list"]
    test_features = pd.read_parquet("data/processed/test_features.parquet")
    saved_test_preds = pd.read_parquet("artifacts/forecasts/lightgbm_test.parquet")
    np.testing.assert_allclose(
        loaded.predict_from_features(test_features)["prediction"].to_numpy(),
        saved_test_preds["prediction"].to_numpy(),
        rtol=1e-12,
        atol=1e-12,
    )

    # Run pipeline twice against an isolated temp metrics_dir so frozen selection.json is untouched
    tmp_metrics_dir = tmp_path / "metrics"
    tmp_metrics_dir.mkdir(parents=True, exist_ok=True)
    for model_name in ("seasonal_naive", "lightgbm", "holt_winters"):
        for split_name in ("validation", "test"):
            src_json = Path("artifacts/metrics") / f"{model_name}_{split_name}.json"
            if src_json.exists():
                shutil.copy2(src_json, tmp_metrics_dir / src_json.name)

    cfg = yaml.safe_load(Path("configs/config.yaml").read_text(encoding="utf-8"))
    cfg.setdefault("paths", {})["metrics_dir"] = str(tmp_metrics_dir)
    tmp_cfg_path = tmp_path / "config.yaml"
    tmp_cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    run_1 = run_model_selection_pipeline(config_path=tmp_cfg_path)
    run_2 = run_model_selection_pipeline(config_path=tmp_cfg_path)
    assert run_1["selection"]["selected_model"] == run_2["selection"]["selected_model"] == "lightgbm"
    assert selection_path.read_bytes() == sel_frozen_bytes

    pd.testing.assert_frame_equal(
        run_1["final_validation_comparison"], run_2["final_validation_comparison"]
    )
    pd.testing.assert_frame_equal(
        run_1["final_test_comparison"], run_2["final_test_comparison"]
    )


def test_percentage_improvement_calculation() -> None:
    """10. Verify percentage MAE improvement formula and zero/negative baseline guard."""
    assert compute_percentage_improvement(100.0, 60.0) == pytest.approx(40.0)
    assert compute_percentage_improvement(80.0, 50.0) == pytest.approx(37.5)
    with pytest.raises(ValueError, match="must be positive"):
        compute_percentage_improvement(0.0, 10.0)
