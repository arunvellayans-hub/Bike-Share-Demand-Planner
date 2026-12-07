# End-to-End Quality Assurance & Integration Audit (Tasks 1–5)

**Date:** 2026-12-06  
**Scope:** Project Setup & Configuration (Task 1), Data Engineering (Task 2), Feature Engineering (Task 3), Seasonal Naive Baseline (Task 4), and LightGBM Model & Tuning (Task 5).

---

## 1. Executive Summary

An end-to-end execution and verification audit across Phases 1–9 confirms that Tasks 1–5 are **functionally sound, leakage-safe, reproducible, and ready for Task 6 (Holt-Winters)**, with **0 Critical** and **0 High** defects remaining. Three **Medium** issues identified during the audit (missing `min_periods_7d_std >= 2` validation guard, missing automated regression tests for weather-mutation / overlap-guard / metrics-edge-cases, and `README.md`/`.gitignore` documentation drift) were fixed and verified with new regression tests (`28 passed in 14.05s`, `0` warnings). Three **Low** items remain documented as non-blocking design/maintenance notes.

---

## 2. Repository and Environment Status

- **Status:** `PASS` (for Tasks 1–5 scope; upcoming Task 6 & 9 packages reserved)
- **Virtual Environment:** `.venv` running **Python 3.14.5** on Windows 11.
  - *Note:* `README.md` recommends Python 3.11 (`py -3.11 -m venv .venv`), while this host only had Python 3.14.5 installed via `py`.
- **Installed Packages Verified in `.venv`:** `pandas==2.3.3`, `numpy==2.5.5`, `pyarrow==26.0.1`, `lightgbm==4.7.0`, `scikit-learn==1.9.1`, `joblib==1.6.0`, `scipy==1.18.1`, `PyYAML==6.0.4`, `pytest==9.2.0`, `pytest-cov==7.1.0`.
  - *Note:* `pandas` is constrained to `<3.0` because `pandas 3.1.2`'s `timezones` C extension was blocked by Windows Application Control policy; `pandas 2.3.3` imports and executes cleanly.
  - *Pending future-task dependencies:* `statsmodels`, `streamlit`, and `plotly` are declared in `requirements.txt` for Tasks 6 and 9 and are not yet installed in `.venv`.
- **Package Imports:** `import src, src.data, src.features, src.models, src.evaluation` completed in `0.0041s` without triggering training or side effects.
- **Directory & Config Integrity:** All expected folders (`app/`, `artifacts/{forecasts,explanations,metrics,models}`, `configs/config.yaml`, `data/{raw,processed}`, `docs/`, `src/*`, `tests/`) exist with no duplicate or conflicting modules.

---

## 3. Data Validation Results

- **Status:** `PASS`
- **Source Integrity:** `data/raw/bike+sharing+dataset.zip` and `hour.csv` remain unmodified. Executed via `python -m src.data.split_data`.
- **Audit Metrics (`artifacts/data_audit_report.md`):**
  - Row count: `17,379` (expected: `17,379`)
  - Original CSV columns: `17` (`18` with constructed `timestamp`)
  - Date range: `2011-01-01` to `2012-12-31`
  - Duplicate timestamps: `0`
  - Missing cells in existing CSV rows: `0`
  - Missing hourly timestamps: `165` (out of `17,544` expected calendar hours; preserved as gaps, never zero-filled)
- **Chronological Splits & Parquet Reload:**

| Split | Rows | Date Range | Missing Hours Preserved | Parquet Reload Verified |
|---|---:|---|---:|---|
| Training | 16,039 | 2011-01-01 to 2012-11-05 | 161 | Yes (`data/processed/train.parquet`) |
| Validation | 670 | 2012-11-06 to 2012-12-03 | 2 | Yes (`data/processed/validation.parquet`) |
| Test | 670 | 2012-12-04 to 2012-12-31 | 2 | Yes (`data/processed/test.parquet`) |

`pd.testing.assert_frame_equal` confirmed exact equality after reloading all three Parquet files.

---

## 4. Feature Leakage Audit Results

- **Status:** `PASS`
- **Structural Guarantees Verified:**
  - All forecast origins are midnight (`00:00:00`), generating exactly `24` target timestamps (`00:00..23:00`) per origin (`674` train origins = `16,176` rows; `28` validation origins = `672` rows; `28` test origins = `672` rows).
  - `FORBIDDEN_PREDICTOR_COLUMNS` (`cnt`, `casual`, `registered`, `weathersit`, `temp`, `atemp`, `hum`, `windspeed`, `instant`, `dteday`) are excluded from `get_predictor_columns()`.
  - Labels (`cnt`) are left-joined only after predictors are constructed and validated, preserving missing target hours as `NaN` (`161` in train, `2` in validation, `2` in test).
- **Leakage Stress Tests (A–E) Executed on `2012-11-20 00:00:00` and All Saved Splits:**
  - **A. Future-target mutation (`cnt`, `casual`, `registered` overwritten after origin):** `PASS` — features identical.
  - **B. Future & full weather mutation (`weathersit`, `temp`, `atemp`, `hum`, `windspeed` overwritten):** `PASS` — features identical.
  - **C. Same-day demand mutation (`cnt` overwritten on `2012-11-20`):** `PASS` — features identical.
  - **D. Missing-history removal (`2012-11-19 14:00:00` dropped):** `PASS` — `lag_24` became `NaN` rather than `0`.
  - **E. Source timestamp proof (`validate_feature_leakage`):** `PASS` across all `674` train origins (`max_source_timestamp = 2012-11-04 23:00:00`), `28` validation origins (`2012-12-02 23:00:00`), and `28` test origins (`2012-12-30 23:00:00`).

---

## 5. Seasonal Naive Audit Results

- **Status:** `PASS`
- **Verified Behaviors:**
  - Uses exact `t - 168h` lookup strictly `< forecast_origin`, producing `24` rows per origin with `prediction_source_timestamp` and `prediction_available`, attaching `actual` afterward.
  - Missing prior timestamps (e.g., Hurricane Sandy outage on `2012-10-30 00:00..12:00` affecting `2012-11-06 00:00..12:00`) remain `prediction = NaN`, `prediction_available = False`.
  - Synthetic 10-day verification test (`2024-01-02 05:00` dropped) independently confirmed exact missing vs present predictions.

---

## 6. LightGBM Audit Results

- **Status:** `PASS`
- **Verified Behaviors:**
  - `verify_split_leakage_safety()` verified chronological separation (`train < validation < test`) and ran `validate_feature_leakage()` before training.
  - Trained solely on `16,015` valid training rows (`161` missing-label rows excluded), preserving `NaN` historical features natively, with fixed `random_state=42`, `n_jobs=1`, and `14` predictors in persisted order (`artifacts/models/lightgbm_config.json`).
  - **Validation-Only Tuning (`artifacts/metrics/lightgbm_tuning.csv`):**
    - Config A (`200`, `0.05`, `15`, `-1`, `20`): Val MAE `53.990483`, RMSE `83.696702`, Peak MAE `117.670772`, Runtime `0.241943s`
    - Config B (`400`, `0.03`, `15`, `-1`, `30`): Val MAE `52.629222`, RMSE `81.821345`, Peak MAE `113.999620`, Runtime `0.446899s`
    - **Config C (`300`, `0.05`, `31`, `-1`, `30`) — Selected:** Val MAE `49.718288`, RMSE `78.404103`, Peak MAE `110.206953`, Runtime `0.486609s`
  - `tune_lightgbm_on_validation()` does not accept or inspect test data; test forecasts use Config C without refitting on test.
  - `artifacts/models/lightgbm_model.joblib` reload (`LightGBMForecaster.load`) reproduced exact saved validation and test prediction arrays (`np.testing.assert_allclose`) and native `pred_contrib=True` additivity.

---

## 7. Independent Metric Verification

- **Status:** `PASS`
- **Method:** All metrics were independently recomputed directly from `artifacts/forecasts/*.parquet` without calling `src.evaluation.metrics`, checking for duplicate timestamps, non-midnight origins, NaN handling, and exact comparison CSV agreement.

| Period | Model | Total | Available Pred | Available Actual | Evaluable | Pred Cov | Eval Cov | MAE | RMSE | Peak-Hour MAE (Evaluable) | Runtime (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| Validation | `seasonal_naive` | 672 | 658 | 670 | 656 | 0.979167 | 0.976190 | 81.347561 | 127.817384 | 159.879518 (`83/84`) | 0.067454 |
| Validation | `lightgbm` | 672 | 672 | 670 | 670 | 1.000000 | 0.997024 | 49.718288 | 78.404103 | 110.206953 (`84/84`) | 0.486609 |
| Test *(Final Holdout)* | `seasonal_naive` | 672 | 670 | 670 | 668 | 0.997024 | 0.994048 | 63.056886 | 110.348224 | 116.940476 (`84/84`) | 0.073675 |
| Test *(Final Holdout)* | `lightgbm` | 672 | 672 | 670 | 670 | 1.000000 | 0.997024 | 40.734185 | 65.290216 | 80.527045 (`84/84`) | 0.014534 *(predict)* |

- **Common Evaluable Subset Check (Coverage-Normalized):**
  - Validation (`n = 656` hours evaluable by both models): Seasonal Naive MAE = `81.347561`, LightGBM MAE = `50.126250`.
  - Test (`n = 668` hours evaluable by both models): Seasonal Naive MAE = `63.056886`, LightGBM MAE = `40.841414`.

---

## 8. Automated Test Results

- **Status:** `PASS`
- `.\.venv\Scripts\python.exe -m pytest -v` (post-fix final run): **`28 passed in 14.05s`**, `0` warnings.
- `pytest-cov` was not initially installed; `pytest-cov 7.1.0` (`coverage 7.18.0`) was installed in `.venv` and executed via `pytest -v --cov=src --cov-report=term-missing`:
  - **`28 passed in 14.40s`**, overall statement coverage **`68%`** (`1,049` statements, `338` missed):
    - `src/features/lag_features.py`: `92%`
    - `src/evaluation/metrics.py`: `87%`
    - `src/features/calendar_features.py`: `85%`
    - `src/data/validate_data.py`: `70%`
    - `src/models/lightgbm_model.py`: `64%`
    - `src/data/split_data.py`: `63%`
    - `src/features/feature_pipeline.py`: `63%`
    - `src/models/seasonal_naive.py`: `60%`
    - `src/data/load_data.py`: `55%`
  - *Uncovered lines* are primarily CLI `if __name__ == "__main__":` entrypoints, `run_*_pipeline()` orchestration functions (which were verified directly via end-to-end execution in Phase 8), and lazy `__init__.py` `__getattr__` branches.

---

## 9. Reproducibility and Offline Checks

- **Status:** `PASS`
- **Two Consecutive Full End-to-End CPU Runs (`split_data` -> `feature_pipeline` -> `seasonal_naive` -> `lightgbm_model`):**
  - Run 1 total runtime: **`64.9606s`** (`data=0.1992s`, `features=39.8035s`, `seasonal_naive=0.1961s`, `lightgbm=24.7618s`)
  - Run 2 total runtime: **`64.4620s`** (`data=0.1401s`, `features=39.4474s`, `seasonal_naive=0.2020s`, `lightgbm=24.6726s`)
  - All 10 generated Parquet artifacts (`train`, `validation`, `test`, `*_features`, and all 4 forecast outputs) matched identically (`pd.testing.assert_frame_equal`) across both runs.
- **Offline & CPU Compatibility:** No internet access or cloud API calls required; 100% CPU execution well under the 600s threshold.

---

## 10. Defects Found and Corrections Made

| Severity | Finding | Evidence | Action Taken |
|---|---|---|---|
| **Medium** | `compute_historical_demand_features()` did not validate `min_periods_7d_std >= 2`, allowing `ddof=1` divide-by-zero if set to `1`. | Code inspection of `src/features/lag_features.py`. | Added explicit `ValueError` validation (`min_periods_7d_std >= 2`, `min_periods_*_mean >= 1`) + regression test `test_invalid_min_periods_raises_value_error`. |
| **Medium** | Missing automated regression tests for future-weather mutation (Stress Test B), split overlap guard (`verify_split_leakage_safety`), and empty/invalid metric inputs. | Audit of `tests/` + coverage gaps (`67%` -> `68%`). | Added regression tests in `tests/test_feature_engineering.py`, `tests/test_lightgbm_model.py`, and `tests/test_seasonal_naive.py`. |
| **Medium** | `README.md` lacked pipeline/test run commands and noted Python 3.11 without fallback; `.gitignore` omitted `artifacts/models/*`. | Phase 1 repository audit. | Updated `README.md` with setup note + full pipeline/test commands and added `artifacts/models/*` to `.gitignore`. |
| **Low** | Unconstrained `LGBMRegressor` outputs 6 small negative predictions on validation (min `-3.86`) and 11 on test (min `-8.70`). | Inspected `lightgbm_validation.parquet` and `lightgbm_test.parquet`. | Left unclipped intentionally to preserve exact additivity of native TreeSHAP `pred_contrib=True` for Task 7; documented in `docs/lightgbm.md`. |
| **Low** | `validate_feature_leakage()` re-indexes `history_df` per origin (~24–39s per full run), and `attach_actuals` logic appears in both model modules. | Phase 8 timing breakdown (`64.5s` total). | Documented as non-blocking optimization/refactor opportunity; runtime is ~9x below 600s limit. |
| **Low** | `statsmodels`, `streamlit`, and `plotly` in `requirements.txt` are not yet installed in `.venv`; host Python is 3.14.5 (`pandas<3.0` needed due to WDAC block on `pandas 3.1.2`). | `pip list` in `.venv` and Phase 1 check. | Documented; install `statsmodels` in Task 6 and `streamlit`/`plotly` in Task 9. |

---

## 11. Remaining Risks and Limitations

1. **Unclipped negative overnight LightGBM predictions:** If downstream operational dashboards or bike-rebalancing plans consume raw forecasts directly, an explicit display/post-processing non-negativity rule (`max(0, prediction)`) should be decided separately from raw model evaluation and TreeSHAP explainability.
2. **Task 6 dependency compatibility on Python 3.14.5:** `statsmodels` has not yet been installed in `.venv`; verify wheel installation and DLL loading cleanly at the start of Task 6.
3. **No weather forecast inputs:** Observed UCI weather columns are excluded to prevent future-weather leakage, which limits accuracy during extreme weather anomalies.

---

## 12. Readiness Recommendation for Task 6

| Area | Status | Evidence |
|---|---|---|
| Data pipeline | `PASS` | `17,379` rows, `17` cols, `0` dups/missing cells, `165` missing hours preserved; exact `16,039 / 670 / 670` Parquet splits verified on reload. |
| Feature engineering | `PASS` | `24` rows/origin, `14` predictors, `NaN` history preserved, `16,176 / 672 / 672` rows generated, `min_periods` guard added and tested. |
| Leakage prevention | `PASS` | Stress tests A–E passed; `validate_feature_leakage` verified all `674 / 28 / 28` origins strictly `< forecast_origin`; labels joined post-generation. |
| Seasonal Naive | `PASS` | Exact `t - 168h` lookup verified on synthetic & real data; validation MAE `81.35`, test MAE `63.06`; missing priors kept unavailable. |
| LightGBM | `PASS` | Leakage check pre-fit; validation-only tuning selected Config C (`49.72` MAE vs `53.99` / `52.63`); test MAE `40.73`; save/load & `pred_contrib` verified. |
| Evaluation metrics | `PASS` | Independent recalculation from Parquet forecasts matched all JSONs and comparison CSVs to `< 1e-5` across MAE, RMSE, peak MAE, and coverage. |
| Automated tests | `PASS` | `28 passed in 14.05s`, `0` warnings (`68%` statement coverage measured with `pytest-cov`). |
| Offline reproducibility | `PASS` | Two consecutive full CPU runs completed in `64.96s` and `64.46s` with identical Parquet outputs and zero network dependencies. |

**Is the project technically reliable enough to proceed to Task 6 (Holt-Winters), or are there issues we must resolve first?**

**Yes — the project is technically reliable and ready to proceed to Task 6 (Holt-Winters).** All data, feature, leakage, baseline, LightGBM, metric, and reproducibility checks pass with zero Critical or High defects remaining. The only prerequisite when starting Task 6 is installing `statsmodels` in `.venv` (and confirming its wheels/DLLs load cleanly under Python 3.14.5 on Windows).
