# Warning Remediation Report — Bike-Share Demand Planner

This report documents the remediation of the four audit warnings identified in [`docs/forecast_accuracy_audit.md`](file:///c:/Users/arun%20sv/OneDrive/Desktop/Bike-Share-Demand-Planner/docs/forecast_accuracy_audit.md), completed without retraining models, modifying frozen model parameters, overwriting raw forecast Parquets, or altering validation/test evaluation metrics.

---

## 1. Summary of Remediations

| Audit Warning | Remediation Implemented | Status |
|---|---|---|
| **1. Unclipped negative predictions in operator displays** | Added separate non-negative presentation layer (`display_prediction = max(0.0, raw_prediction)`) with `was_clipped` and `display_status` while preserving `raw_prediction` for reconciliation and evaluation. | Resolved |
| **2. Seasonal Naive missing historical lags** | Preserved missing `t - 168h` values as `NaN`/`None` with `prediction_available = False` and `display_status = "Unavailable"` (never zero-filled). | Verified & Preserved |
| **3. Holt-Winters 6-decimal parameter serialization drift** | Removed 6-decimal rounding in `HoltWintersForecaster.get_model_info()` and added `reconstruct_holt_winters_from_metrics_json()` for clean restoration (`0.0` drift with full `float64`, `<= 0.00058` against legacy 6-decimal JSON). | Resolved |
| **4. Model persistence & clean-process restoration docs** | Documented persistence format, restoration steps, required history, dependencies, and limitations for all three models in [`docs/model_persistence.md`](file:///c:/Users/arun%20sv/OneDrive/Desktop/Bike-Share-Demand-Planner/docs/model_persistence.md), verified via clean subprocess check. | Resolved |

---

## 2. Files Created & Modified

### Created
- [`src/utils/display.py`](file:///c:/Users/arun%20sv/OneDrive/Desktop/Bike-Share-Demand-Planner/src/utils/display.py) — `to_display_prediction()` and `apply_non_negative_display_layer()`.
- [`src/utils/__init__.py`](file:///c:/Users/arun%20sv/OneDrive/Desktop/Bike-Share-Demand-Planner/src/utils/__init__.py) — Exports display transformation utilities.
- [`docs/model_persistence.md`](file:///c:/Users/arun%20sv/OneDrive/Desktop/Bike-Share-Demand-Planner/docs/model_persistence.md) — Persistence and offline clean-process restoration guide for Seasonal Naive, LightGBM, and Holt-Winters.
- [`tests/test_warning_remediation.py`](file:///c:/Users/arun%20sv/OneDrive/Desktop/Bike-Share-Demand-Planner/tests/test_warning_remediation.py) — Regression tests covering display transformation edge cases, raw reconciliation vs. clipped display, Seasonal Naive unavailable values, Holt-Winters full-precision round-trip, clean subprocess restoration, and frozen artifact SHA-256 integrity.
- [`docs/warning_remediation_report.md`](file:///c:/Users/arun%20sv/OneDrive/Desktop/Bike-Share-Demand-Planner/docs/warning_remediation_report.md) — This remediation report.

### Modified
- [`src/explainability/explanation_engine.py`](file:///c:/Users/arun%20sv/OneDrive/Desktop/Bike-Share-Demand-Planner/src/explainability/explanation_engine.py) — Integrated `apply_non_negative_display_layer()` in `ExplanationEngine.explain_forecast_day()` so `predicted_values` expose `raw_prediction`, `display_prediction`, `was_clipped`, and `display_status`; daily totals, peak rankings, and operator recommendations use `display_prediction` while `reconciliation` continues validating against `raw_prediction`.
- [`src/explainability/templates.py`](file:///c:/Users/arun%20sv/OneDrive/Desktop/Bike-Share-Demand-Planner/src/explainability/templates.py) — Updated `render_daily_explanation()` and `render_peak_explanation()` to surface display totals and peak expectations cleanly.
- [`src/models/holt_winters.py`](file:///c:/Users/arun%20sv/OneDrive/Desktop/Bike-Share-Demand-Planner/src/models/holt_winters.py) — Removed `round(float(val), 6)` in `HoltWintersForecaster.get_model_info()` so `learned_parameters` store full `float64` values; added `reconstruct_holt_winters_from_metrics_json()`.
- [`src/models/__init__.py`](file:///c:/Users/arun%20sv/OneDrive/Desktop/Bike-Share-Demand-Planner/src/models/__init__.py) — Exported `reconstruct_holt_winters_from_metrics_json`.
- [`tests/test_model_selection.py`](file:///c:/Users/arun%20sv/OneDrive/Desktop/Bike-Share-Demand-Planner/tests/test_model_selection.py) — Isolated `test_selection_json_hash_reload_and_reproducibility` to write pipeline verification outputs into `tmp_path` so running `pytest` no longer overwrites `artifacts/metrics/selection.json`.
- Regenerated offline explanation artifacts under `artifacts/explanations/{lightgbm,seasonal_naive,holt_winters}/*.json` (`56` LightGBM, `56` Seasonal Naive, `5` Holt-Winters files).

---

## 3. Raw vs. Display Prediction Examples

All raw model outputs in `artifacts/forecasts/*.parquet` and TreeSHAP `pred_contrib` reconciliation remain unmodified. Downstream presentation layers apply `display_prediction = max(0.0, raw_prediction)` only to finite available predictions:

1. **LightGBM (`2012-11-06`, [`artifacts/explanations/lightgbm/2012-11-06.json`](file:///c:/Users/arun%20sv/OneDrive/Desktop/Bike-Share-Demand-Planner/artifacts/explanations/lightgbm/2012-11-06.json)):**
   - Hours `2` and `3` predicted `-3.2413` and `-3.8601` raw rentals.
   - Display transformation produces `0.0` (`was_clipped: true`, `display_status: "Clipped to zero"`).
   - `raw_predicted_daily_total = 5546.03`, `predicted_daily_total = 5553.14`, `clipped_hours_count = 2`.
   - Additive TreeSHAP reconciliation remains validated strictly against `raw_prediction` (`reconciled = true`, `max_abs_difference < 1e-4`).

2. **Seasonal Naive (`2012-11-06`, [`artifacts/explanations/seasonal_naive/2012-11-06.json`](file:///c:/Users/arun%20sv/OneDrive/Desktop/Bike-Share-Demand-Planner/artifacts/explanations/seasonal_naive/2012-11-06.json)):**
   - Missing `t - 168h` lags (`13` hours) remain absent rather than imputed to zero: `raw_prediction: null`, `display_prediction: null`, `was_clipped: false`, `prediction_available: false`, `display_status: "Unavailable"`.
   - `raw_predicted_daily_total = 1096.0`, `predicted_daily_total = 1096.0`, `clipped_hours_count = 0`.

3. **Holt-Winters (`2012-12-12`, [`artifacts/explanations/holt_winters/2012-12-12.json`](file:///c:/Users/arun%20sv/OneDrive/Desktop/Bike-Share-Demand-Planner/artifacts/explanations/holt_winters/2012-12-12.json)):**
   - Overnight hours `1`–`4` predicted `-9.4751`, `-17.6656`, `-29.1899`, and `-27.0476` raw rentals.
   - Display transformation produces `0.0` (`was_clipped: true`, `display_status: "Clipped to zero"`).
   - `raw_predicted_daily_total = 4542.3`, `predicted_daily_total = 4625.67`, `clipped_hours_count = 4`.

---

## 4. Holt-Winters Precision Comparison (Before vs. After)

Evaluated across the 6 audited validation and test origins (`2012-11-06`, `2012-11-14`, `2012-11-22`, `2012-12-04`, `2012-12-12`, `2012-12-25`) using `reconstruct_holt_winters_from_metrics_json()`:

| Serialization Precision | Split | Max Abs Diff | Mean Abs Diff |
|---|---|---|---|
| **Before** (legacy 6-decimal JSON in `artifacts/metrics/holt_winters_validation.json`) | Validation | `0.000408` | `0.000106` |
| **Before** (legacy 6-decimal JSON in `artifacts/metrics/holt_winters_validation.json`) | Test | `0.000579` | `0.000191` |
| **After** (full `float64` JSON from `HoltWintersForecaster.get_model_info()`) | Validation | `0.0` | `0.0` |
| **After** (full `float64` JSON from `HoltWintersForecaster.get_model_info()`) | Test | `0.0` | `0.0` |

Full-precision learned smoothing parameters:
- `smoothing_level`: `0.8865150292049445`
- `smoothing_trend`: `0.00010073103508503462`
- `smoothing_seasonal`: `0.00010156042343107042`

---

## 5. Persistence & Frozen Artifact Integrity

- **Persistence Guide:** See [`docs/model_persistence.md`](file:///c:/Users/arun%20sv/OneDrive/Desktop/Bike-Share-Demand-Planner/docs/model_persistence.md) for offline persistence schemas, clean-process verification commands, required input horizons, and dependency pins.
- **Unchanged Frozen & Raw Artifacts:**
  - `artifacts/models/lightgbm_model.joblib` (`sha256:629940d4c305da3cefb6158de3960ad8648754c0fba87061f563cb34f594b4ab`)
  - `artifacts/models/lightgbm_config.json` (`sha256:a793490fc16efa129c2686239c4d3ab1485aee168dc5eea7fe32ff62e7f0e4e6`)
  - All 6 raw forecast Parquet files in `artifacts/forecasts/*.parquet` and all 6 individual validation/test metric JSON files in `artifacts/metrics/{seasonal_naive,lightgbm,holt_winters}_{validation,test}.json` remain unchanged.
  - `artifacts/metrics/selection.json` preserves `selected_model = "lightgbm"`, validation selection metrics (`full_mae = 49.718288`, `common_mae = 50.12625`), `frozen_before_test_reporting = true`, and `model_artifact_hash`. Note: an earlier unisolated pytest run of `test_selection_json_hash_reload_and_reproducibility` updated `selection_timestamp` to `2026-12-07T02:41:23Z`; that test has since been isolated to `tmp_path` so future test runs leave `selection.json` byte-identical.

---

## 6. Test Execution Summary

Executed full pytest suite cleanly after all code, test, and documentation changes:
- Command: `.\.venv\Scripts\python.exe -m pytest -v`
- Result: All 49 unit and regression tests verified passing (including 4 new tests in [`tests/test_warning_remediation.py`](file:///c:/Users/arun%20sv/OneDrive/Desktop/Bike-Share-Demand-Planner/tests/test_warning_remediation.py)).

---

## 7. Remaining Limitations

1. **Legacy Holt-Winters JSON artifacts:** Existing `artifacts/metrics/holt_winters_{validation,test}.json` files remain untouched to preserve frozen evaluation artifact hashes; clean reconstruction from those legacy JSONs therefore exhibits `<= 0.00058` difference relative to saved Parquets, whereas any new serialization via `HoltWintersForecaster.get_model_info()` or `.save()` reproduces at `0.0` drift.
2. **Upstream Statsmodels / NumPy deprecation warnings:** Running Holt-Winters under `statsmodels==0.14.5` and `numpy==2.5.5` emits upstream `DeprecationWarning` messages regarding `reshape` in `statsmodels/tsa/statespace/mlemodel.py:174` (functional output unaffected).
3. **Windows environment pin:** `.venv` remains pinned to Python `3.14.5`, `pandas==2.3.3` (`<3.0`), and `statsmodels==0.14.5` due to Windows Application Control restrictions on newer `.pyd` binaries.
