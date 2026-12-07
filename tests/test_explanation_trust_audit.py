"""Automated explainability trustworthiness & faithfulness audit tests (read-only on frozen artifacts)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.explainability.comparable_days import compute_comparable_day_stats
from src.explainability.explanation_engine import ExplanationEngine
from src.explainability.model_adapters import (
    HoltWintersExplanationAdapter,
    LightGBMExplanationAdapter,
    SeasonalNaiveExplanationAdapter,
)
from src.features.calendar_features import extract_calendar_reference
from src.features.feature_pipeline import generate_features_for_origin
from src.models.lightgbm_model import LightGBMForecaster
from src.models.seasonal_naive import SeasonalNaiveForecaster
from src.utils.display import apply_non_negative_display_layer


def test_explanation_artifact_coverage_and_raw_display_separation() -> None:
    """Verify artifact counts (56 LGB, 56 SN, 5 HW) and raw vs display prediction invariants."""
    exp_root = Path("artifacts/explanations")
    if not exp_root.exists():
        pytest.skip("Explanation artifacts directory not present.")

    lgb_files = sorted((exp_root / "lightgbm").glob("*.json"))
    sn_files = sorted((exp_root / "seasonal_naive").glob("*.json"))
    hw_files = sorted((exp_root / "holt_winters").glob("*.json"))

    assert len(lgb_files) == 56
    assert len(sn_files) == 56
    assert len(hw_files) == 5

    for fpath in lgb_files + sn_files + hw_files:
        d = json.loads(fpath.read_text(encoding="utf-8"))
        assert len(d["predicted_values"]) == 24
        avail = [pv for pv in d["predicted_values"] if pv["prediction_available"]]
        for pv in avail:
            raw_v = float(pv["raw_prediction"])
            disp_v = float(pv["display_prediction"])
            assert disp_v == pytest.approx(max(0.0, raw_v), abs=1e-4)
            assert pv["was_clipped"] is (raw_v < 0.0)
            if raw_v < 0.0:
                assert pv["display_status"] == "Clipped to zero"

        # Top-3 peaks must match descending sort of display_prediction (ties broken by ascending hour)
        expected_top3 = [
            int(x["hour"])
            for x in sorted(avail, key=lambda r: (-float(r["display_prediction"]), int(r["hour"])))[:3]
        ]
        assert [int(p["hour"]) for p in d["top_three_peaks"]] == expected_top3


def test_lightgbm_treeshap_reconciles_with_raw_not_display_on_clipped_hours() -> None:
    """Verify TreeSHAP pred_contrib + bias matches raw_prediction even when display_prediction=0."""
    model_path = Path("artifacts/models/lightgbm_model.joblib")
    if not model_path.exists():
        pytest.skip("LightGBM model artifact not found.")

    full_hist = pd.concat(
        [
            pd.read_parquet("data/processed/train.parquet"),
            pd.read_parquet("data/processed/validation.parquet"),
            pd.read_parquet("data/processed/test.parquet"),
        ],
        ignore_index=True,
    )
    cal_ref = extract_calendar_reference(full_hist)
    model = LightGBMForecaster.load(model_path)

    origin_ts = pd.Timestamp("2012-11-06 00:00:00")
    strict_hist = full_hist.loc[pd.to_datetime(full_hist["timestamp"]) < origin_ts]
    feats = generate_features_for_origin(strict_hist, origin_ts, calendar_reference=cal_ref)
    raw_preds = model.predict_from_features(feats)["prediction"].to_numpy(dtype="float64")
    contribs = model.predict_contributions(feats)

    np.testing.assert_allclose(contribs.sum(axis=1), raw_preds, rtol=0.0, atol=1e-9)
    # Hours 2 and 3 have negative raw predictions clipped to 0 in display layer
    assert raw_preds[2] < 0.0 and contribs[2].sum() == pytest.approx(raw_preds[2], abs=1e-9)
    assert raw_preds[3] < 0.0 and contribs[3].sum() == pytest.approx(raw_preds[3], abs=1e-9)


def test_lightgbm_and_seasonal_naive_perturbation_faithfulness() -> None:
    """Perturb temporary copies of inputs and verify predictions move consistently with explanations."""
    model_path = Path("artifacts/models/lightgbm_model.joblib")
    if not model_path.exists():
        pytest.skip("LightGBM model artifact not found.")

    full_hist = pd.concat(
        [
            pd.read_parquet("data/processed/train.parquet"),
            pd.read_parquet("data/processed/validation.parquet"),
        ],
        ignore_index=True,
    )
    cal_ref = extract_calendar_reference(full_hist)
    model = LightGBMForecaster.load(model_path)

    origin_ts = pd.Timestamp("2012-11-14 00:00:00")
    strict_hist = full_hist.loc[pd.to_datetime(full_hist["timestamp"]) < origin_ts].copy()
    feats = generate_features_for_origin(strict_hist, origin_ts, calendar_reference=cal_ref)
    row_orig = feats.iloc[[8]].copy()
    row_pert = row_orig.copy()
    row_pert["lag_168"] = float(row_orig["lag_168"].iloc[0]) + 150.0

    pred_orig = float(model.predict_from_features(row_orig)["prediction"].iloc[0])
    pred_pert = float(model.predict_from_features(row_pert)["prediction"].iloc[0])
    assert pred_pert > pred_orig

    # Seasonal Naive +100 perturbation on t - 168h shifts only hour 8 by +100
    pert_hist = strict_hist.copy()
    src_mask = pd.to_datetime(pert_hist["timestamp"]) == pd.Timestamp("2012-11-07 08:00:00")
    pert_hist.loc[src_mask, "cnt"] = float(pert_hist.loc[src_mask, "cnt"].iloc[0]) + 100.0

    sn = SeasonalNaiveExplanationAdapter(SeasonalNaiveForecaster(168))
    out_orig = ExplanationEngine(strict_hist).explain_forecast_day("seasonal_naive", sn, origin_ts)
    out_pert = ExplanationEngine(pert_hist).explain_forecast_day("seasonal_naive", sn, origin_ts)
    deltas = [
        float(b["raw_prediction"]) - float(a["raw_prediction"])
        for a, b in zip(out_orig["predicted_values"], out_pert["predicted_values"])
    ]
    assert deltas[8] == pytest.approx(100.0)
    assert max(abs(d) for i, d in enumerate(deltas) if i != 8) == pytest.approx(0.0)


def test_deterministic_peak_tie_breaking_and_test_actual_invariance() -> None:
    """Verify ties break by earliest hour and test-day actuals never leak into explanations."""
    df = pd.DataFrame(
        {
            "target_timestamp": pd.date_range("2024-01-01", periods=6, freq="h"),
            "prediction": [100.0, 250.0, 250.0, 200.0, 200.0, 50.0],
            "prediction_available": [True] * 6,
        }
    )
    disp = apply_non_negative_display_layer(df)
    disp["hour"] = pd.to_datetime(disp["target_timestamp"]).dt.hour
    top3 = disp.sort_values(["display_prediction", "hour"], ascending=[False, True], kind="mergesort").head(3)
    assert top3["hour"].tolist() == [1, 2, 3]

    model_path = Path("artifacts/models/lightgbm_model.joblib")
    if not model_path.exists():
        pytest.skip("LightGBM model artifact not found.")

    full_hist = pd.concat(
        [
            pd.read_parquet("data/processed/train.parquet"),
            pd.read_parquet("data/processed/validation.parquet"),
            pd.read_parquet("data/processed/test.parquet"),
        ],
        ignore_index=True,
    )
    lgb_adapter = LightGBMExplanationAdapter(LightGBMForecaster.load(model_path))
    pert_hist = full_hist.copy()
    pert_hist.loc[
        pd.to_datetime(pert_hist["timestamp"]).dt.strftime("%Y-%m-%d") == "2012-12-12", "cnt"
    ] = 99999.0

    exp_clean = ExplanationEngine(full_hist).explain_forecast_day("lightgbm", lgb_adapter, "2012-12-12")
    exp_pert = ExplanationEngine(pert_hist).explain_forecast_day("lightgbm", lgb_adapter, "2012-12-12")
    assert exp_clean == exp_pert


def test_holt_winters_trend_ablation_direction() -> None:
    """Verify ablating trend in temporary Holt-Winters copy shifts forecast in reported trend direction."""
    hw_metrics_path = Path("artifacts/metrics/holt_winters_validation.json")
    if not hw_metrics_path.exists():
        pytest.skip("Holt-Winters validation metrics JSON not found.")

    hw_info = json.loads(hw_metrics_path.read_text(encoding="utf-8"))["model_info"]
    lp = hw_info["learned_parameters"]
    full_hist = pd.concat(
        [
            pd.read_parquet("data/processed/train.parquet"),
            pd.read_parquet("data/processed/validation.parquet"),
        ],
        ignore_index=True,
    )
    origin_ts = pd.Timestamp("2012-11-14 00:00:00")
    strict_hist = full_hist.loc[pd.to_datetime(full_hist["timestamp"]) < origin_ts]

    with_trend = HoltWintersExplanationAdapter(
        trend=True,
        damped_trend=False,
        seasonal_periods=168,
        history_window_days=42,
        learned_params=[lp["smoothing_level"], lp["smoothing_trend"], lp["smoothing_seasonal"]],
    ).explain_origin(strict_hist, origin_ts)

    no_trend = HoltWintersExplanationAdapter(
        trend=False,
        damped_trend=False,
        seasonal_periods=168,
        history_window_days=42,
        learned_params=[lp["smoothing_level"], lp["smoothing_seasonal"]],
    ).explain_origin(strict_hist, origin_ts)

    trend_sum = float(with_trend["components_summary"]["daily_trend_sum"])
    delta = float(with_trend["daily_predicted_total"]) - float(no_trend["daily_predicted_total"])
    assert (trend_sum < 0 and delta < 0) or (trend_sum >= 0 and delta >= 0)


def test_clipped_summary_wording_consistency_across_zero_one_multi_and_missing() -> None:
    """Phase 1 (W1): Verify plain-language summary accurately reports 0, 1, multiple clipped hours & missing data."""
    exp_root = Path("artifacts/explanations")
    if not exp_root.exists():
        pytest.skip("Explanation artifacts directory not present.")

    # 1. No clipping: 2012-12-12 LightGBM
    no_clip = json.loads((exp_root / "lightgbm/2012-12-12.json").read_text(encoding="utf-8"))
    de_nc = no_clip["daily_explanation"]
    assert de_nc["clipped_hours_count"] == 0
    assert de_nc["predicted_daily_total"] == de_nc["raw_predicted_daily_total"]
    assert "negative before display adjustment" not in de_nc["operator_summary"]
    assert "floored to 0 rentals" not in de_nc["operator_summary"]

    # 2. One clipped hour: 2012-11-15 LightGBM
    one_clip = json.loads((exp_root / "lightgbm/2012-11-15.json").read_text(encoding="utf-8"))
    de_1 = one_clip["daily_explanation"]
    assert de_1["clipped_hours_count"] == 1
    assert de_1["predicted_daily_total"] > de_1["raw_predicted_daily_total"]
    assert "1 hourly raw model prediction(s) were negative before display adjustment" in de_1["operator_summary"]
    assert "unadjusted raw model total" in de_1["operator_summary"]
    assert "not clipped at zero" not in de_1["operator_summary"]

    # 3. Multiple clipped hours: 2012-11-06 LightGBM (2) & 2012-12-12 Holt-Winters (4)
    for rel_path, expected_clipped in (
        ("lightgbm/2012-11-06.json", 2),
        ("holt_winters/2012-12-12.json", 4),
    ):
        multi = json.loads((exp_root / rel_path).read_text(encoding="utf-8"))
        de_m = multi["daily_explanation"]
        assert de_m["clipped_hours_count"] == expected_clipped
        assert de_m["predicted_daily_total"] > de_m["raw_predicted_daily_total"]
        assert (
            f"{expected_clipped} hourly raw model prediction(s) were negative before display adjustment"
            in de_m["operator_summary"]
        )
        assert "not clipped at zero" not in de_m["operator_summary"]

    # 4. Missing predictions preserved as None/Unavailable: 2012-11-06 Seasonal Naive
    sn_miss = json.loads((exp_root / "seasonal_naive/2012-11-06.json").read_text(encoding="utf-8"))
    unavail = [p for p in sn_miss["predicted_values"] if not p["prediction_available"]]
    assert len(unavail) == 13
    assert all(p["raw_prediction"] is None and p["display_prediction"] is None for p in unavail)
    assert "cannot provide a forecast for 13 hour(s)" in sn_miss["daily_explanation"]["operator_summary"]


def test_lightgbm_separates_historical_and_attribution_baselines() -> None:
    """Phase B (3.1): LightGBM explanation separates historical demand comparison from TreeSHAP baseline."""
    exp_path = Path("artifacts/explanations/lightgbm/2012-12-12.json")
    if not exp_path.exists():
        pytest.skip("LightGBM explanation artifact not present.")

    payload = json.loads(exp_path.read_text(encoding="utf-8"))
    de = payload["daily_explanation"]
    summary = de["operator_summary"]

    assert de["model_attribution_baseline"] is not None
    assert de["comparable_reference_total"] is not None
    assert abs(de["model_attribution_baseline"] - de["comparable_reference_total"]) > 100.0
    assert "Historical demand comparison:" in summary
    assert "Model attribution comparison" in summary
    assert "internal training expected-value baseline" in summary
    assert "separate from the comparable historical average" in summary


def test_seasonal_naive_partial_forecast_compares_matching_hours_only() -> None:
    """Phase B (3.2): Partial Seasonal Naive days compare only matching available hours."""
    exp_root = Path("artifacts/explanations")
    if not exp_root.exists():
        pytest.skip("Explanation artifacts directory not present.")

    partial_cases = [
        ("2012-11-06", 11),
        ("2012-11-15", 23),
        ("2012-12-06", 23),
        ("2012-12-31", 23),
    ]
    for date_str, expected_hrs in partial_cases:
        payload = json.loads((exp_root / f"seasonal_naive/{date_str}.json").read_text(encoding="utf-8"))
        de = payload["daily_explanation"]
        comp = payload["comparable_day_stats"]

        avail_hours = [p["hour"] for p in payload["predicted_values"] if p["prediction_available"]]
        assert len(avail_hours) == expected_hrs
        assert de["comparison_scope"] == "matched_available_hours"
        assert de["matched_hours_count"] == expected_hrs

        hourly_ref = comp["hourly_reference_mean"]
        expected_matched_ref = round(sum(float(hourly_ref[str(h)]) for h in avail_hours), 2)
        assert de["comparable_reference_total"] == pytest.approx(expected_matched_ref, abs=0.02)
        assert de["comparable_reference_total"] < comp["reference_daily_total"]
        assert f"Across the same {expected_hrs} matching available hour(s)" in de["operator_summary"]


def test_saved_metrics_match_raw_predictions_not_display_clipped() -> None:
    """Phase B (3.3): Saved MAE/RMSE in artifacts/metrics use raw predictions, not zero-clipped display values."""
    import numpy as np
    import pandas as pd

    for split in ("validation", "test"):
        for model_name in ("lightgbm", "holt_winters", "seasonal_naive"):
            fc_path = Path(f"artifacts/forecasts/{model_name}_{split}.parquet")
            met_path = Path(f"artifacts/metrics/{model_name}_{split}.json")
            if not fc_path.exists() or not met_path.exists():
                pytest.skip("Forecast or metric artifact missing.")

            df = pd.read_parquet(fc_path)
            saved = json.loads(met_path.read_text(encoding="utf-8"))
            valid = df[df["prediction"].notna() & df["actual"].notna()]
            raw_mae = round(float((valid["actual"] - valid["prediction"]).abs().mean()), 6)
            raw_rmse = round(float(np.sqrt(((valid["actual"] - valid["prediction"]) ** 2).mean())), 6)

            assert saved["mae"] == pytest.approx(raw_mae, abs=1e-6)
            assert saved["rmse"] == pytest.approx(raw_rmse, abs=1e-6)

            if (valid["prediction"] < 0).any():
                disp_mae = round(float((valid["actual"] - valid["prediction"].clip(lower=0.0)).abs().mean()), 6)
                assert saved["mae"] != disp_mae

