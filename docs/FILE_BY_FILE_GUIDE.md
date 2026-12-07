# File-by-File Codebase Guide — Bike-Share Demand Planner (Tasks 1–9)

Related guides: [Project Architecture](PROJECT_ARCHITECTURE.md) | [Artifacts & Outputs Guide](ARTIFACTS_AND_OUTPUTS_GUIDE.md) | [End-to-End Execution Guide](END_TO_END_EXECUTION_GUIDE.md)

---

## 1. Root & Configuration Files

### `configs/config.yaml`
- **Type:** YAML configuration (`3,704` bytes).
- **Responsibilities:** Single source of truth for project-relative `paths`, `data` columns (`leakage_cols`, `known_future_calendar_cols`, `observed_only_weather_cols`), `split` sizes (`validation_days: 28`, `test_days: 28`), `features` lag/rolling windows and `min_periods`, `models` tuning grids (`Config A/B/C` for LightGBM & Holt-Winters), `evaluation`, `explainability`, and `dashboard.allow_runtime_training: false`.
- **Used by:** `load_config()` in `src/data/load_data.py` and all `run_*_pipeline()` entry points.

### `requirements.txt`
- **Type:** Pip dependency specification (`148` bytes).
- **Exact Contents:** `pandas>=2.1,<3.0`, `numpy>=1.26`, `pyarrow>=15.0`, `lightgbm>=4.1`, `scikit-learn>=1.4`, `statsmodels==0.14.5`, `streamlit>=1.32`, `plotly>=5.18`, `pyyaml>=6.0`, `pytest>=8.0`. (Note: `streamlit` and `plotly` are pre-pinned for Task 10; `joblib` is installed as a transitive dependency of `scikit-learn`.)

### `.gitignore`
- **Type:** Git ignore rules (`473` bytes). Excludes `.venv/`, `__pycache__/`, `.pytest_cache/`, OS/IDE files, logs, and generated `data/processed/*`, `artifacts/{forecasts,explanations,metrics,models}/*`.

### `README.md`
- **Type:** Project overview (`4,051` bytes). Note: mentions planned `src/validation/` and `app/` (Task 10); actual implemented backend packages under `src/` are `data`, `features`, `models`, `evaluation`, `explainability`, and `utils`.

---

## 2. Source Modules (`src/`)

### `src/__init__.py` & Package `__init__.py` Files
- `src/__init__.py` (`0` bytes) marks `src` as a package.
- `src/data/__init__.py`, `src/features/__init__.py`, `src/models/__init__.py`, `src/evaluation/__init__.py`, `src/explainability/__init__.py`, and `src/utils/__init__.py` each use lazy `__getattr__(name)` exports so `python -m src.<pkg>.<mod>` does not emit circular/double-import `RuntimeWarning`s.

### `src/data/load_data.py`
- **Purpose:** Loads `configs/config.yaml` and reads `hour.csv` directly from `data/raw/bike+sharing+dataset.zip` without mutating raw files.
- **Important Functions:**
  - `load_config(config_path="configs/config.yaml") -> dict`
  - `resolve_dataset_zip_path(zip_path, raw_dir, member_name) -> Path`
  - `construct_hourly_timestamp(df, date_col="dteday", hour_col="hr", timestamp_col="timestamp") -> pd.DataFrame`
  - `load_hourly_data_from_zip(...) -> pd.DataFrame`
  - `load_hourly_data_from_config(config_path="configs/config.yaml") -> pd.DataFrame`
- **Example:**
  ```python
  from src.data.load_data import load_hourly_data_from_config
  df = load_hourly_data_from_config("configs/config.yaml")
  ```

### `src/data/validate_data.py`
- **Purpose:** Validates schema, numeric types, duplicate timestamps, missing CSV cells, and hourly timeline gaps (preserving gaps as missing rather than zero-filling).
- **Important Classes/Functions:**
  - `ValidationReport` (`is_valid`, `to_dict()`)
  - `detect_missing_hours(timestamps, freq="h") -> pd.DatetimeIndex`
  - `validate_hourly_data(df, expected_columns, numeric_columns, ...) -> ValidationReport`
  - `format_audit_report(report, split_summaries=None) -> str` & `save_audit_report(...) -> Path`
- **Writes:** `artifacts/data_audit_report.md` when called from `split_data.py`.

### `src/data/split_data.py`
- **Purpose:** Performs chronological `train` / `validation` (`28d`) / `test` (`28d`) splitting and saves processed Parquets.
- **Important Classes/Functions:**
  - `ChronologicalSplits` (dataclass holding `train`, `validation`, `test` DataFrames)
  - `split_chronological(df, timestamp_col="timestamp", validation_days=28, test_days=28) -> ChronologicalSplits`
  - `summarize_splits(splits, timestamp_col="timestamp") -> dict`
  - `save_splits_parquet(splits, output_dir) -> dict[str, Path]`
  - `run_data_pipeline(config_path="configs/config.yaml")` (`__main__` entry point)
- **Writes:** `data/processed/{train,validation,test}.parquet`, `artifacts/data_audit_report.md`.

### `src/features/calendar_features.py`
- **Purpose:** Builds leak-free known-future calendar predictors (`hour`, `day_of_week`, `day_of_month`, `month`, `is_weekend`, `is_holiday`, `is_workingday`, `season`).
- **Important Functions:**
  - `extract_calendar_reference(df, timestamp_col="timestamp") -> pd.DataFrame` (maps dates to `holiday` and `season`)
  - `generate_calendar_features(target_timestamps, calendar_reference=None) -> pd.DataFrame`

### `src/features/lag_features.py`
- **Purpose:** Computes historical demand lags (`lag_24`, `lag_48`, `lag_168`) and same-hour rolling statistics (`rolling_mean_7d_same_hour`, `rolling_mean_28d_same_hour`, `rolling_std_7d_same_hour`) strictly from `timestamp < forecast_origin`.
- **Important Classes/Functions:**
  - `IndexedTargetHistory`
  - `build_target_history_index(history_df, timestamp_col="timestamp", target_col="cnt")`
  - `_lookup_strictly_before_origin(history_series, lookup_timestamps, origin_ts)` (returns `NaN` for any timestamp `>= origin_ts` or missing hour)
  - `compute_historical_demand_features(...) -> pd.DataFrame`

### `src/features/feature_pipeline.py`
- **Purpose:** Orchestrates 24-hour origin-aware feature generation, supervised dataset construction, and leakage validation.
- **Important Functions:**
  - `get_predictor_columns() -> list[str]` (exact 14 predictors; excludes `cnt`, `casual`, `registered`, and weather)
  - `build_horizon_timestamps(forecast_origin, horizon_hours=24) -> pd.DatetimeIndex`
  - `generate_features_for_origin(history_df, forecast_origin, ...) -> pd.DataFrame`
  - `validate_feature_leakage(...)` (independently recomputes features from `< origin` and raises `ValueError` on mismatch)
  - `list_midnight_origins(...)`, `build_supervised_dataset(...)`, `run_feature_pipeline(config_path="configs/config.yaml")`
- **Writes:** `data/processed/{sample,train,validation,test}_features.parquet`.

### `src/models/seasonal_naive.py`
- **Purpose:** 168-hour Seasonal Naive baseline (`prediction(t) = cnt(t - 168h)` strictly `< origin`; missing lags yield `NaN` and `prediction_available=False`).
- **Important Classes/Functions:**
  - `SeasonalNaiveForecaster` (`fit`, `predict`, `get_model_info`)
  - `attach_actuals`, `evaluate_rolling_origin`, `run_seasonal_naive_pipeline`
- **Writes:** `artifacts/forecasts/seasonal_naive_{validation,test}.parquet`, `artifacts/metrics/seasonal_naive_{validation,test}.json`.

### `src/models/lightgbm_model.py`
- **Purpose:** `LGBMRegressor` forecasting model with validation tuning, `joblib` persistence, and native TreeSHAP `pred_contrib=True` support.
- **Important Classes/Functions:**
  - `LightGBMForecaster` (`__init__`, `fit`, `predict_from_features`, `predict`, `predict_contributions`, `get_model_config`, `save`, `load`)
  - `attach_actuals_for_evaluation`, `verify_split_leakage_safety`, `tune_lightgbm_on_validation`, `build_model_comparison_table`, `run_lightgbm_pipeline`
- **Writes:** `artifacts/models/lightgbm_model.joblib`, `artifacts/models/lightgbm_config.json`, `artifacts/forecasts/lightgbm_{validation,test}.parquet`, `artifacts/metrics/lightgbm_{validation,test}.json`, `artifacts/metrics/lightgbm_tuning.csv`, `artifacts/metrics/model_comparison_{validation,test}.csv`.

### `src/models/holt_winters.py`
- **Purpose:** State-space Holt-Winters (`seasonal_periods=168`, `NaN`-preserving `1h` grid, `nanmean` initial states) with validation tuning and clean-process JSON reconstruction.
- **Important Classes/Functions:**
  - `compute_nan_safe_initial_states(series, seasonal_periods, has_trend)`
  - `HoltWintersForecaster` (`fit`, `predict`, `get_model_info` [full `float64`], `save`, `get_model_config`, `load`)
  - `reconstruct_holt_winters_from_metrics_json(metrics_json_path, history_df, forecast_origin, ...)`
  - `evaluate_holt_winters_rolling_origin`, `tune_holt_winters_on_validation`, `add_common_subset_metrics`, `run_holt_winters_pipeline`
- **Writes:** `artifacts/forecasts/holt_winters_{validation,test}.parquet`, `artifacts/metrics/holt_winters_{validation,test}.json`, `artifacts/metrics/holt_winters_tuning.csv`, updated comparison CSVs.

### `src/evaluation/metrics.py` & `src/evaluation/model_selection.py`
- **Purpose:** Coverage-aware evaluation (`MAE`, `RMSE`, `peak_hour_mae`, `prediction_coverage`, `evaluation_coverage`), common-subset alignment, validation-only selection, and SHA-256 manifest freezing.
- **Important Functions:**
  - `compute_forecast_metrics(...)`, `save_metrics_json(...)`
  - `recalculate_metrics_from_forecasts`, `align_common_evaluation_subset`, `evaluate_models_on_split`, `select_final_model_from_validation`, `compute_file_sha256`, `compute_percentage_improvement`, `run_model_selection_pipeline`
- **Writes:** `artifacts/metrics/selection.json`, `artifacts/metrics/model_selection_report.json`, `artifacts/metrics/{final_validation_comparison,final_test_comparison,common_subset_comparison}.csv`.

### `src/utils/display.py`
- **Purpose:** Presentation-layer non-negative display transformation (`display_prediction = max(0, raw_prediction)` for available forecasts; `NaN` preserved as `"Unavailable"`).
- **Important Functions:** `to_display_prediction(raw_prediction, prediction_available=True)`, `apply_non_negative_display_layer(forecast_df, raw_col="prediction", available_col="prediction_available")`.

### `src/explainability/` (`comparable_days.py`, `model_adapters.py`, `reliability.py`, `templates.py`, `explanation_engine.py`)
- **`comparable_days.py`:** `ComparableDayStats`, `compute_comparable_day_stats()` — 4-tier historical fallback strictly `< forecast_origin` over complete 24h days.
- **`model_adapters.py`:** `FactorContribution`, `FEATURE_DISPLAY_MAP`, `LightGBMExplanationAdapter` (`pred_contrib`), `SeasonalNaiveExplanationAdapter` (`168h` lookup), `HoltWintersExplanationAdapter` (Kalman `level`, `trend`, `seasonal` decomposition).
- **`reliability.py`:** `ReliabilityAssessment`, `assess_forecast_reliability()` — deterministic non-interval warnings (`Normal reliability` vs `Less reliable`).
- **`templates.py`:** `validate_operator_text()` (blocks technical tokens like `lag_168`, `cnt`, `hum`), `_build_operator_recommendation()` (1–2h system-wide heuristic), `render_daily_explanation()`, `render_peak_explanation()`.
- **`explanation_engine.py`:** `ExplanationEngine.explain_forecast_day(model_name, adapter, forecast_origin)`, `save_explanation_artifact()`, `run_explainability_pipeline()` (generates `56` LGB, `56` SN, `5` HW demo JSONs under `artifacts/explanations/`).

---

## 3. Test Suite (`tests/`)

All `9` test modules (`55` tests total, verified `55 passed` in `137.32s`):
- `tests/test_data_pipeline.py` (`7` tests): ZIP loading, timestamp construction, duplicate/missing-hour/missing-cell detection, chronological splits, Parquet engine guard, real dataset regression.
- `tests/test_feature_engineering.py` (`8` tests): calendar features, 24h origins, lags/rolling stats, perturbation invariance, `min_periods` validation, missing-hour `NaN` preservation, target exclusion, leakage detector.
- `tests/test_seasonal_naive.py` (`7` tests): `168h` lookup, missing-history `Unavailable`, future-value invariance, rolling coverage, peak MAE, reproducibility, edge cases.
- `tests/test_lightgbm_model.py` (`6` tests): forbidden column rejection, fit/predict/NaN handling, validation-only tuning, timestamp alignment, `joblib` save/load + `pred_contrib`, split leakage verification.
- `tests/test_holt_winters.py` (`6` tests): `168h` origin, no future observations, `NaN` preservation, minimum history enforcement, save/load consistency, tuning/test isolation.
- `tests/test_model_selection.py` (`5` tests): common subset alignment, independent recalculation, validation-only selection guard, isolated `tmp_path` repeatability + frozen `selection.json` SHA-256 check, percentage improvement.
- `tests/test_explainability.py` (`6` tests): no future leakage/repeatability, TreeSHAP reconciliation + no jargon, SN reference & missing history, HW component isolation, comparable-day fallback tiers, reliability & model switching.
- `tests/test_warning_remediation.py` (`4` tests): display clipping cases, raw reconciliation vs display clipping, HW full-precision round-trip, clean subprocess restoration + frozen SHA-256 verification.
- `tests/test_explanation_trust_audit.py` (`6` tests): `56/56/5` coverage + raw/display separation, TreeSHAP on clipped hours, LGB & SN perturbations, peak tie-breaking + test-actual invariance, HW trend ablation, `W1` wording across `0`/`1`/multiple clipped hours & missing data.

---

## 4. Technical Reports & Documentation (`docs/`)

Key reports under `docs/`: `feature_dictionary.md`, `seasonal_naive.md`, `lightgbm.md`, `holt_winters.md`, `model_selection.md`, `explainability_validation.md`, `quality_audit_tasks_1_to_5.md`, `forecast_accuracy_audit.md`, `warning_remediation_report.md`, `model_persistence.md`, `explanation_trust_audit.md`, `task9_independent_explanation_audit.md`, `tasks_1_9_final_acceptance_report.md`, `LOCAL_SETUP.md`, `PACKAGING_VERIFICATION.md`, and this architecture/onboarding suite.
