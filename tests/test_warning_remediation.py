"""Regression tests for non-negative display layer, SN missing data, HW precision, and restoration."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src.explainability.explanation_engine import ExplanationEngine
from src.explainability.model_adapters import (
    HoltWintersExplanationAdapter,
    LightGBMExplanationAdapter,
    SeasonalNaiveExplanationAdapter,
)
from src.features.feature_pipeline import build_supervised_dataset
from src.models.holt_winters import (
    HoltWintersForecaster,
    reconstruct_holt_winters_from_metrics_json,
)
from src.models.lightgbm_model import LightGBMForecaster
from src.models.seasonal_naive import SeasonalNaiveForecaster
from src.utils.display import apply_non_negative_display_layer, to_display_prediction


def test_display_layer_handles_positive_zero_negative_and_nan() -> None:
    """Task 1: Verify raw_prediction preserved and display_prediction clips only < 0."""
    df = pd.DataFrame(
        {
            "target_timestamp": pd.date_range("2024-01-01", periods=5, freq="h"),
            "prediction": [125.4, 0.0, -4.2, np.nan, -0.01],
            "prediction_available": [True, True, True, False, True],
        }
    )

    out = apply_non_negative_display_layer(df)

    # Raw values untouched
    assert out["raw_prediction"].iloc[0] == pytest.approx(125.4)
    assert out["raw_prediction"].iloc[1] == pytest.approx(0.0)
    assert out["raw_prediction"].iloc[2] == pytest.approx(-4.2)
    assert np.isnan(out["raw_prediction"].iloc[3])
    assert out["raw_prediction"].iloc[4] == pytest.approx(-0.01)

    # Display values clipped only for negative available predictions; NaN never becomes 0
    assert out["display_prediction"].iloc[0] == pytest.approx(125.4)
    assert out["display_prediction"].iloc[1] == pytest.approx(0.0)
    assert out["display_prediction"].iloc[2] == pytest.approx(0.0)
    assert np.isnan(out["display_prediction"].iloc[3])
    assert out["display_prediction"].iloc[4] == pytest.approx(0.0)

    assert out["was_clipped"].tolist() == [False, False, True, False, True]
    assert out["display_status"].tolist() == [
        "Available",
        "Available",
        "Clipped to zero",
        "Unavailable",
        "Clipped to zero",
    ]

    # Scalar helper checks
    assert to_display_prediction(50.0, True) == (50.0, False, "Available")
    assert to_display_prediction(0.0, True) == (0.0, False, "Available")
    assert to_display_prediction(-3.5, True) == (0.0, True, "Clipped to zero")
    assert to_display_prediction(np.nan, False) == (None, False, "Unavailable")
    assert to_display_prediction(None, True) == (None, False, "Unavailable")


def test_explanation_reconciliation_uses_raw_while_display_clips_negative() -> None:
    """Task 1 & 2: Verify LightGBM reconciliation uses raw predictions while display clips negatives."""
    if not Path("artifacts/models/lightgbm_model.joblib").exists():
        pytest.skip("Trained LightGBM artifact not found.")

    train_df = pd.read_parquet("data/processed/train.parquet")
    val_df = pd.read_parquet("data/processed/validation.parquet")
    hist = pd.concat([train_df, val_df], ignore_index=True)

    # 2012-11-06 has 2 negative LightGBM overnight predictions and 13 missing Seasonal Naive hours
    lgb_model = LightGBMForecaster.load("artifacts/models/lightgbm_model.joblib")
    engine = ExplanationEngine(hist)

    exp_lgb = engine.explain_forecast_day(
        model_name="lightgbm",
        adapter=LightGBMExplanationAdapter(lgb_model),
        forecast_origin="2012-11-06 00:00:00",
    )
    assert exp_lgb["reconciliation"]["reconciled"] is True
    assert exp_lgb["reconciliation"]["max_abs_difference"] < 1e-4
    assert exp_lgb["daily_explanation"]["clipped_hours_count"] == 2
    assert (
        exp_lgb["daily_explanation"]["predicted_daily_total"]
        > exp_lgb["daily_explanation"]["raw_predicted_daily_total"]
    )
    clipped_items = [p for p in exp_lgb["predicted_values"] if p["was_clipped"]]
    assert len(clipped_items) == 2
    for item in clipped_items:
        assert item["raw_prediction"] < 0
        assert item["display_prediction"] == 0.0
        assert item["display_status"] == "Clipped to zero"

    # Task 2: Seasonal Naive missing t-168h stays NaN/None and labeled Unavailable (never 0)
    exp_sn = engine.explain_forecast_day(
        model_name="seasonal_naive",
        adapter=SeasonalNaiveExplanationAdapter(SeasonalNaiveForecaster(168)),
        forecast_origin="2012-11-06 00:00:00",
    )
    unavail_items = [p for p in exp_sn["predicted_values"] if not p["prediction_available"]]
    assert len(unavail_items) == 13
    for item in unavail_items:
        assert item["raw_prediction"] is None
        assert item["display_prediction"] is None
        assert item["was_clipped"] is False
        assert item["display_status"] == "Unavailable"


def test_holt_winters_full_precision_serialization_and_sample_reproduction(
    tmp_path: Path,
) -> None:
    """Task 3: Verify full float64 serialization removes 6-decimal drift and sample origins match."""
    ts = pd.date_range("2024-01-01", periods=16 * 24, freq="h")
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "cnt": 200.0 + 70.0 * np.sin(2.0 * np.pi * ts.hour / 24.0),
        }
    )
    origin = pd.Timestamp("2024-01-17 00:00:00")
    model = HoltWintersForecaster(
        trend=True, damped_trend=False, seasonal_periods=168, maxiter=2
    ).fit(df, cutoff_origin=origin)

    info = model.get_model_info()
    # Full float64 parameters must NOT be truncated to 6 decimals
    for val in info["learned_parameters"].values():
        assert isinstance(val, float)

    json_file = tmp_path / "hw_full.json"
    json_file.write_text(json.dumps({"model_info": info}), encoding="utf-8")

    restored = reconstruct_holt_winters_from_metrics_json(json_file, df, origin)
    np.testing.assert_allclose(
        restored.predict(origin)["prediction"].to_numpy(),
        model.predict(origin)["prediction"].to_numpy(),
        rtol=0.0,
        atol=1e-12,
    )

    # Also verify existing validation JSON reproduces sample real origins within 1e-3
    if Path("artifacts/metrics/holt_winters_validation.json").exists():
        train_df = pd.read_parquet("data/processed/train.parquet")
        val_df = pd.read_parquet("data/processed/validation.parquet")
        test_df = pd.read_parquet("data/processed/test.parquet")
        full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

        saved_val = pd.read_parquet("artifacts/forecasts/holt_winters_validation.parquet")
        saved_test = pd.read_parquet("artifacts/forecasts/holt_winters_test.parquet")

        for d_str, saved_df in (
            ("2012-11-14", saved_val),
            ("2012-12-12", saved_test),
        ):
            orig = pd.Timestamp(f"{d_str} 00:00:00")
            hw_r = reconstruct_holt_winters_from_metrics_json(
                "artifacts/metrics/holt_winters_validation.json", full_df, orig
            )
            preds = hw_r.predict(orig)["prediction"].to_numpy()
            truth = saved_df.loc[saved_df["forecast_origin"] == orig, "prediction"].to_numpy()
            assert float(np.max(np.abs(preds - truth))) < 1e-3


def test_clean_process_restoration_and_frozen_artifacts_unchanged() -> None:
    """Task 4 & 5: Verify clean subprocess restoration and unchanged frozen selection/hash."""
    sel_path = Path("artifacts/metrics/selection.json")
    if not sel_path.exists():
        pytest.skip("Frozen selection artifact not present.")

    sel = json.loads(sel_path.read_text(encoding="utf-8"))
    actual_sha = (
        "sha256:"
        + hashlib.sha256(Path(sel["model_artifact_path"]).read_bytes()).hexdigest()
    )
    assert actual_sha == sel["model_artifact_hash"]
    assert sel["selected_model"] == "lightgbm"
    assert sel["frozen_before_test_reporting"] is True

    # Clean subprocess restoration test
    code = (
        "import pandas as pd; "
        "from src.models.seasonal_naive import SeasonalNaiveForecaster; "
        "from src.models.lightgbm_model import LightGBMForecaster; "
        "from src.models.holt_winters import reconstruct_holt_winters_from_metrics_json; "
        "tr=pd.read_parquet('data/processed/train.parquet'); "
        "va=pd.read_parquet('data/processed/validation.parquet'); "
        "h=pd.concat([tr,va], ignore_index=True); "
        "o=pd.Timestamp('2012-11-14 00:00:00'); "
        "assert len(SeasonalNaiveForecaster(168).fit(h[h['timestamp']<o]).predict(o))==24; "
        "assert len(LightGBMForecaster.load('artifacts/models/lightgbm_model.joblib').predict(h,o))==24; "
        "assert len(reconstruct_holt_winters_from_metrics_json('artifacts/metrics/holt_winters_validation.json',h,o).predict(o))==24"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
