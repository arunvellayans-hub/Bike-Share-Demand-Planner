# Forecast Accuracy, Integrity & Reproducibility Audit

**Overall Audit Status:** `PASS WITH WARNINGS`  
**Audit Date:** 2026-12-07  
**Machine-Readable Summary:** `artifacts/metrics/forecast_accuracy_audit.json`

---

## 1. Audit Scope and Methodology

This independent audit verified all saved forecasting artifacts across **Seasonal Naive**, **LightGBM**, and **Holt-Winters** without retraining, retuning, or altering `selection.json`, saved models, forecast Parquets, or existing metric reports. Actual demand (`cnt`) was read directly from `hour.csv` inside `data/raw/bike+sharing+dataset.zip` and aligned against the expected 672-hour calendar grids for validation (`2012-11-06` to `2012-12-03`) and final holdout test (`2012-12-04` to `2012-12-31`).

---

## 2. Artifact Integrity Results (Phase 1)

- **Expected artifacts present:** `100%` of forecast Parquets, metric JSONs, tuning CSVs, comparison CSVs, dataset splits, and feature datasets exist and load cleanly.
- **Forecast structure checks (all 6 Parquet files):**
  - `672` rows per split, `672` unique monotonically increasing `target_timestamp` values.
  - All `forecast_origin` values at `00:00:00` with exactly `24` hourly timestamps per origin and `0` mismatched origins.
- **Frozen LightGBM artifact verification:**
  - `artifacts/models/lightgbm_model.joblib` SHA-256: `sha256:629940d4c305da3cefb6158de3960ad8648754c0fba87061f563cb34f594b4ab` (exact match to `artifacts/metrics/selection.json`).
  - `feature_names_in_` matches `lightgbm_config.json` and `selection.json` (`14` features in exact order).
- **Persistence note:** LightGBM has a serialized `.joblib` file in `artifacts/models/`; Seasonal Naive (parameterless) and Holt-Winters store model configurations and learned smoothing parameters in `artifacts/metrics/{model}_{split}.json` rather than `.joblib` files.

---

## 3. Independent Validation Metrics (`2012-11-06` to `2012-12-03`, 672 Hours)

| Model | Valid Pred | Missing Pred | Valid Actual | Missing Actual | MAE | RMSE | Peak-Hour MAE (Valid/Total) | Pred Cov | Eval Cov | Fit / Param Time (s) | Predict Time (s) |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `seasonal_naive` | 658 | 14 | 670 | 2 | 81.347561 | 127.817384 | 159.879518 (`83/84`) | 0.979167 | 0.976190 | 0.0000 | 0.0675 |
| `lightgbm` | 672 | 0 | 670 | 2 | **49.718288** | **78.404103** | 110.206953 (`84/84`) | **1.000000** | **0.997024** | 0.4708 | 0.0158 |
| `holt_winters` | 672 | 0 | 670 | 2 | 62.486664 | 101.608092 | **103.997673** (`84/84`) | **1.000000** | **0.997024** | 213.1662 *(incl. 31.19s MLE)* | 1.2413 |

---

## 4. Independent Final Test Metrics (`2012-12-04` to `2012-12-31`, 672 Hours)

*(Final holdout evaluation — untouched and never used for model selection.)*

| Model | Valid Pred | Missing Pred | Valid Actual | Missing Actual | MAE | RMSE | Peak-Hour MAE (Valid/Total) | Pred Cov | Eval Cov | Fit Time (s) | Predict Time (s) |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `seasonal_naive` | 670 | 2 | 670 | 2 | 63.056886 | 110.348224 | 116.940476 (`84/84`) | 0.997024 | 0.994048 | 0.0000 | 0.0737 |
| `lightgbm` | 672 | 0 | 670 | 2 | **40.734185** | **65.290216** | **80.527045** (`84/84`) | **1.000000** | **0.997024** | 0.4708 *(train)* | 0.0145 |
| `holt_winters` | 672 | 0 | 670 | 2 | 59.271425 | 102.184640 | 90.739870 (`84/84`) | **1.000000** | **0.997024** | 248.5997 *(filter)* | 1.2068 |

**Discrepancies vs. existing saved metric reports:** **None (`0` discrepancies `> 1e-6`).** All independently recalculated MAE, RMSE, peak-hour MAE, and coverage values match `artifacts/metrics/*.json` and `final_*_comparison.csv`.

---

## 5. Full Available-Data vs. Common-Subset Comparison

- **Validation Common Subset (`n = 656` hours):** Excludes `14` missing `seasonal_naive` predictions (`2012-11-06 00:00..12:00` and `2012-11-15 03:00`) + `2` missing actuals (`2012-11-08 03:00`, `2012-11-29 03:00`).
  - `seasonal_naive`: MAE `81.347561` (full `81.347561`), RMSE `127.817384`, Peak MAE `161.595238` (`84` peaks).
  - `lightgbm`: MAE **`50.126250`** (full `49.718288`), RMSE `78.954869`, Peak MAE `110.237928` (`84` peaks).
  - `holt_winters`: MAE `62.782476` (full `62.486664`), RMSE `102.325047`, Peak MAE `104.525873` (`84` peaks).
- **Test Common Subset (`n = 668` hours):** Excludes `2` missing `seasonal_naive` predictions (`2012-12-06 03:00`, `2012-12-31 04:00`) + `2` missing actuals (`2012-12-24 04:00`, `2012-12-25 03:00`).
  - `seasonal_naive`: MAE `63.056886`, RMSE `110.348224`, Peak MAE `116.940476`.
  - `lightgbm`: MAE **`40.841414`**, RMSE `65.387292`, Peak MAE **`80.527045`**.
  - `holt_winters`: MAE `59.408471`, RMSE `102.334831`, Peak MAE `90.739870`.

---

## 6. Forecast Anomaly Findings (Phase 3)

Across all 6 forecast files: `0` `inf` values, `0` unexpected `NaN`s when `prediction_available=True`, `0` zero predictions, `0` values exceeding training max (`977`), `0` constant runs `>= 3` hours, and `0` repeated 24h day profiles.

1. **Negative overnight predictions (Warning — raw predictions intentionally preserved):**
   - `lightgbm/validation`: `6` predictions `< 0`, minimum **`-3.8601`** at `2012-11-06 03:00:00` (actual: `4.0`).
   - `lightgbm/test`: `11` predictions `< 0`, minimum **`-8.6991`** at `2012-12-23 07:00:00` (actual: `19.0`).
   - `holt_winters/validation`: `77` predictions `< 0`, minimum **`-77.3637`** at `2012-11-08 04:00:00` (actual: `10.0`).
   - `holt_winters/test`: `70` predictions `< 0`, minimum **`-69.3245`** at `2012-12-21 03:00:00` (actual: `3.0`).
   - *Cause & impact:* Unconstrained regression / additive state-space subtraction during ultra-low overnight hours; raw outputs are preserved so `pred_contrib=True` and component decompositions remain exact.
2. **Missing prediction sequences (`prediction_available = False`):**
   - `seasonal_naive/validation`: `14` unavailable predictions (`2012-11-06 00:00..12:00` from Hurricane Sandy on `2012-10-30`, and `2012-11-15 03:00`).
   - `seasonal_naive/test`: `2` unavailable predictions (`2012-12-06 03:00`, `2012-12-31 04:00`).
3. **Abrupt consecutive-hour jumps (`> 400` rentals/hour):**
   - `seasonal_naive/test`: `2` morning post-rush drops (`2012-12-10 09:00`: `731 -> 308`, actual `284`; `2012-12-19 09:00`: `688 -> 285`, actual `317`), matching real rush-hour transitions.
   - `lightgbm/test`: `1` evening rush ramp (`2012-12-10 17:00`: `281.77 -> 687.06`, actual `616`).
   - `holt_winters/validation`: `4` rush-hour transitions (`2012-11-07 09:00`: `857.93 -> 422.70`, actual `368`; `2012-11-07 17:00`: `558.93 -> 968.54`, actual `517` — notable post-storm level overshoot; `2012-11-08 09:00`: `684.80 -> 265.88`, actual `275`; `2012-11-15 09:00`: `739.06 -> 331.19`, actual `323`).

---

## 7. Leakage Audit Results (Phase 4)

- `validate_feature_leakage` passed across all `674` training origins (`max_source_timestamp = 2012-11-04 23:00:00`), `28` validation origins (`2012-12-02 23:00:00`), and `28` test origins (`2012-12-30 23:00:00`).
- `train_features["target_timestamp"].max()` is strictly `< 2012-11-06 00:00:00`; `cnt`, `casual`, `registered`, and all weather fields are absent from `get_predictor_columns()`.
- All 4 targeted stress tests on temporary copies passed: mutating future actuals (`>= origin`), future weather, and validation/test targets left earlier LightGBM and Seasonal Naive predictions bit-for-bit identical (`atol=0`), and dropping a historical hour produced `lag_24 = NaN`.

---

## 8. Model-Specific Verification & Reproducibility (Phases 5–6)

- **Seasonal Naive:** Verified across all 672 validation + 672 test rows against raw `hour.csv` (`exact_168h_raw_max_diff = 0.0`); sample reproduction `max_abs_diff = 0.0`, `mean_abs_diff = 0.0`.
- **LightGBM:** Reloaded `lightgbm_model.joblib`; reproduced all `672` validation + `672` test predictions with `repro_max_abs_diff = 0.0`, `repro_mean_abs_diff = 0.0`. Native `pred_contrib=True` sums matched raw predictions within `2.50e-12` (val) and `2.39e-12` (test).
- **Holt-Winters:** Reproduced 3 validation (`2012-11-06`, `2012-11-14`, `2012-11-22`) and 3 test (`2012-12-04`, `2012-12-12`, `2012-12-25`) origins (`144` hours total) strictly using history ending at `origin - 1h` with `NaN`s preserved: validation `max_abs_diff = 0.000408` (`mean = 0.000106`), test `max_abs_diff = 0.000579` (`mean = 0.000191`) due to 6-decimal rounding of `learned_parameters` in `holt_winters_validation.json`.

---

## 9. Known Limitations & Overall Verdict

- **Overall Status:** **`PASS WITH WARNINGS`**
- **Critical / High Defects:** **None (`0`).**
- **Warnings Documented:**
  1. Unclipped negative overnight predictions in LightGBM (`6` val / `11` test, down to `-8.70`) and Holt-Winters (`77` val / `70` test, down to `-77.36`) — display/operational planning layers should clamp displayed counts at `0` while keeping raw artifacts unclipped for exact contribution/component reconciliation.
  2. `14` validation and `2` test unavailable predictions in Seasonal Naive from missing `t - 168h` records.
  3. 6-decimal rounding of Holt-Winters smoothing parameters in JSON (`< 0.0006` replay variance).
  4. No weather forecast features due to absence of historical weather forecast archives in the UCI dataset.
- **Safe to proceed:** **Yes** — all forecasting, metric, leakage, and selection artifacts are verified accurate, untouched, and reproducible.
