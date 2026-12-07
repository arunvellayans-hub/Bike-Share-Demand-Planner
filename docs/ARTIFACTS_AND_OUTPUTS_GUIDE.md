# Artifacts and Outputs Guide — Bike-Share Demand Planner

Related guides: [Project Architecture](PROJECT_ARCHITECTURE.md) | [File-by-File Guide](FILE_BY_FILE_GUIDE.md) | [Model Persistence](model_persistence.md)

> **Frozen Artifact Rule:** The **15 frozen files** marked **FROZEN = Yes** below have verified SHA-256 hashes recorded in [`tasks_1_9_final_acceptance_report.json`](../artifacts/metrics/tasks_1_9_final_acceptance_report.json) and must **not** be modified or regenerated.

---

## 1. Processed Data & Feature Parquets (`data/processed/`)

| Artifact | Format & Shape | Created By | Read By | Runtime Req | Regenerable | Frozen |
|---|---|---|---|---|---|---|
| `data/processed/train.parquet` | Parquet (`16039 x 18`) | `src.data.split_data` | `feature_pipeline`, `seasonal_naive`, `holt_winters`, `explanation_engine` | Yes | Yes | No |
| `data/processed/validation.parquet` | Parquet (`670 x 18`) | `src.data.split_data` | `feature_pipeline`, `seasonal_naive`, `holt_winters`, `explanation_engine` | Yes | Yes | No |
| `data/processed/test.parquet` | Parquet (`670 x 18`) | `src.data.split_data` | `feature_pipeline`, `seasonal_naive`, `holt_winters`, `explanation_engine` | Yes | Yes | No |
| `data/processed/train_features.parquet` | Parquet (`16176 x 18`) | `src.features.feature_pipeline` | `src.models.lightgbm_model` | For training | Yes | No |
| `data/processed/validation_features.parquet` | Parquet (`672 x 18`) | `src.features.feature_pipeline` | `lightgbm_model`, `model_selection` | For eval | Yes | No |
| `data/processed/test_features.parquet` | Parquet (`672 x 18`) | `src.features.feature_pipeline` | `lightgbm_model`, `test_model_selection` | For eval | Yes | No |
| `data/processed/sample_features.parquet` | Parquet | `src.features.feature_pipeline` | Inspection / diagnostics | No | Yes | No |

- **Raw Split Schema (`train/validation/test.parquet`):** `instant` (`int64`), `dteday` (`object`), `season`, `yr`, `mnth`, `hr`, `holiday`, `weekday`, `workingday`, `weathersit` (`int64`), `temp`, `atemp`, `hum`, `windspeed` (`float64`), `casual`, `registered`, `cnt` (`int64`), `timestamp` (`datetime64[ns]`).
- **Feature Table Schema (`*_features.parquet`):** `forecast_origin`, `target_timestamp` (`datetime64[ns]`), `target_hour`, `hour`, `day_of_week`, `day_of_month`, `month` (`int32`), `is_weekend`, `is_holiday`, `is_workingday`, `season` (`int8`), `lag_24`, `lag_48`, `lag_168`, `rolling_mean_7d_same_hour`, `rolling_mean_28d_same_hour`, `rolling_std_7d_same_hour` (`float64`), `cnt` (`float64` label).

---

## 2. Persisted Models (`artifacts/models/`)

| Artifact | Format | Created By | Read By | Runtime Req | Frozen |
|---|---|---|---|---|---|
| `artifacts/models/lightgbm_model.joblib` | Joblib dict (`827,544` bytes) | `src.models.lightgbm_model` | `LightGBMForecaster.load()`, `model_selection`, `explanation_engine` | Yes | **Yes** |
| `artifacts/models/lightgbm_config.json` | JSON (`768` bytes) | `src.models.lightgbm_model` | `model_selection`, audits | Yes | **Yes** |

- **`lightgbm_model.joblib` loading:** `LightGBMForecaster.load("artifacts/models/lightgbm_model.joblib")` loads `format_version`, `init_params`, fitted `LGBMRegressor`, `feature_names_in` (`14` predictors), `train_sample_count` (`16015`), `excluded_missing_label_count` (`161`), and `fit_runtime_seconds`.
- **`lightgbm_config.json` keys:** `model_name`, `config_label` (`"Config C"`), `objective`, `n_estimators` (`300`), `learning_rate` (`0.05`), `num_leaves` (`31`), `max_depth` (`-1`), `min_child_samples` (`30`), `random_state` (`42`), `n_jobs` (`1`), `feature_columns`, `feature_count` (`14`), `is_fitted`, `train_sample_count`, `excluded_missing_label_count`, `fit_runtime_seconds`, `supports_native_pred_contrib`.

---

## 3. Saved Forecast Parquets (`artifacts/forecasts/`) — ALL 6 FROZEN

All 6 files have `672` rows (`28` midnight origins × `24` hours) and are **FROZEN = Yes** (used by `model_selection.py` and the dashboard):
- `lightgbm_validation.parquet`, `lightgbm_test.parquet`
- `holt_winters_validation.parquet`, `holt_winters_test.parquet`
- `seasonal_naive_validation.parquet`, `seasonal_naive_test.parquet`

**Columns:** `forecast_origin` (`datetime64[ns]`), `target_timestamp` (`datetime64[ns]`), `actual` (`float64`), `prediction` (`float64` — unclipped raw output, `NaN` when unavailable), `model_name` (`str`), `prediction_available` (`bool`), plus `prediction_source_timestamp` (`datetime64[ns]`) on `seasonal_naive_*.parquet`.

**Sample Record (`lightgbm_validation.parquet`):**
`{'forecast_origin': '2012-11-06 00:00:00', 'target_timestamp': '2012-11-06 00:00:00', 'actual': 19.0, 'prediction': 20.1489, 'model_name': 'lightgbm', 'prediction_available': True}`

---

## 4. Metrics, Selection & Comparison Artifacts (`artifacts/metrics/`)

| Artifact | Format | Created By | Frozen | Purpose & Key Fields |
|---|---|---|---|---|
| `selection.json` | JSON | `model_selection.py` | **Yes** | Frozen champion manifest: `selected_model` (`"lightgbm"`), `validation_metrics`, `common_subset_sample_count` (`656`), `model_artifact_hash`, `feature_list`, `frozen_before_test_reporting: true`. |
| `{seasonal_naive,lightgbm,holt_winters}_{validation,test}.json` (6 files) | JSON | Model pipelines | **Yes** | `mae`, `rmse`, `peak_hour_mae`, `prediction_coverage`, `evaluation_coverage`, `evaluable_count`, `runtime_seconds`, `model_info`/`model_config` (HW includes `learned_parameters` for reconstruction). |
| `model_selection_report.json` | JSON | `model_selection.py` | No | Combined validation & test holdout comparison, percentage improvements, `dashboard_suitability`. |
| `final_{validation,test}_comparison.csv`, `common_subset_comparison.csv` | CSV | `model_selection.py` | No | Side-by-side full & common-subset metrics for all 3 models. |
| `{lightgbm,holt_winters}_tuning.csv` | CSV | Model tuning | No | Validation tuning metrics for `Config A`, `Config B`, `Config C`. |
| `model_comparison_{validation,test}.csv` | CSV | Model pipelines | No | Historical model comparison tables updated through Task 6. |
| `forecast_accuracy_audit.json`, `explanation_trust_audit.json`, `task9_independent_explanation_audit.json`, `tasks_1_9_final_acceptance_report.json` | JSON | Independent audits | No | Machine-readable QA & acceptance audit evidence. |

---

## 5. Offline Explanation JSONs (`artifacts/explanations/`)

- **Files:** `artifacts/explanations/lightgbm/{YYYY-MM-DD}.json` (`56` files), `seasonal_naive/{YYYY-MM-DD}.json` (`56` files), `holt_winters/{YYYY-MM-DD}.json` (`5` demo files: `2012-11-06`, `2012-11-14`, `2012-11-22`, `2012-12-12`, `2012-12-25`).
- **Created by:** `src.explainability.explanation_engine` (`run_explainability_pipeline()` or on-demand `ExplanationEngine.explain_forecast_day()`).
- **Frozen:** No (regenerable offline).
- **Top-level keys:** `explanation_version` (`"1.0.0"`), `forecast_origin`, `forecast_date`, `model_identifier`, `model_version`, `calendar_profile`, `predicted_values` (`24` hourly records with `raw_prediction`, `display_prediction`, `was_clipped`, `display_status`, `prediction_available`), `daily_explanation` (`predicted_daily_total`, `raw_predicted_daily_total`, `clipped_hours_count`, `operator_summary`, `operator_recommendation`, `main_factors`), `top_three_peaks` (`3` peak objects), `comparable_day_stats`, `reliability` (`status`, `reasons`, `flags`, `is_calibrated_interval: false`), `fact_sources`, `reconciliation`, `model_limitations`.
