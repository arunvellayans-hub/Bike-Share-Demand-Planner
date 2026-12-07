# Model Persistence & Clean-Process Restoration Guide

This document specifies how each forecasting model in the Bike-Share Demand Planner is persisted, restored, and verified in a clean Python process under the offline architecture.

---

## 1. Summary Table

| Model | Persisted Artifact(s) | What Is Reconstructed | Required Input History | Reproducibility |
|---|---|---|---|---|
| **Seasonal Naive** | `artifacts/metrics/seasonal_naive_{validation,test}.json` (`model_info`) | `SeasonalNaiveForecaster(season_length_hours=168, horizon_hours=24)` | Hourly `timestamp` + `cnt` strictly `< forecast_origin` (specifically `target_timestamp - 168h`) | Exact (`0.0` diff) |
| **LightGBM** *(Selected)* | `artifacts/models/lightgbm_model.joblib`, `artifacts/models/lightgbm_config.json`, `artifacts/metrics/selection.json` | Fitted `LightGBMForecaster` + `LGBMRegressor` + exact 14-feature order (`feature_names_in_`) | Origin-safe feature vector from `timestamp < forecast_origin` (up to 28 prior days for rolling baseline) | Exact (`0.0` diff; SHA-256 verified) |
| **Holt-Winters** | `artifacts/metrics/holt_winters_validation.json` (`model_info.learned_parameters`) | `HoltWintersForecaster` state-space model with frozen smoothing parameters `(alpha, beta, gamma)` | Continuous `1h` grid (`NaN`s preserved) ending at `origin - 1h`, trailing `42` days (`>= 336h`, `>= 168` non-missing) | `<= 0.0006` with legacy 6-dec JSON; `0.0` with full float64 serialization |

---

## 2. Model-by-Model Restoration Procedures

### A. Seasonal Naive (`src/models/seasonal_naive.py`)
- **What is persisted:** Seasonal period (`168`), horizon (`24`), and history bounds in `artifacts/metrics/seasonal_naive_{validation,test}.json`. No binary model weights exist because the model is deterministic and parameter-free.
- **What is reconstructed:** Instantiate `SeasonalNaiveForecaster(season_length_hours=168, horizon_hours=24)` and call `.fit(history_strictly_before_origin)`.
- **Required input history:** Processed Parquet splits (`data/processed/train.parquet`, `validation.parquet`, `test.parquet`) strictly filtered `< forecast_origin`. Missing timestamps must remain absent (never zero-filled).
- **Dependencies:** `pandas`, `numpy`, `pyarrow`.
- **Expected reproducibility:** Exact (`max_abs_diff = 0.0`).
- **Limitations:** Any missing observation at `t - 168h` yields an unavailable forecast (`NaN`, `prediction_available=False`).

### B. LightGBM (`src/models/lightgbm_model.py`) — Frozen Champion
- **What is persisted:** Portable dictionary payload inside `artifacts/models/lightgbm_model.joblib` (verified SHA-256 `sha256:629940d4c305da3cefb6158de3960ad8648754c0fba87061f563cb34f594b4ab`), paired with `artifacts/models/lightgbm_config.json` and `artifacts/metrics/selection.json`.
  - Payload fields: `format_version`, `init_params`, fitted `LGBMRegressor`, `feature_names_in` (`14` predictors in exact order), `train_sample_count` (`16015`), `excluded_missing_label_count` (`161`), and `fit_runtime_seconds`.
- **What is reconstructed:** `LightGBMForecaster.load("artifacts/models/lightgbm_model.joblib")` restores the full fitted estimator without needing to retrain or load from `__main__`.
- **Required input history:** For origin-based inference `model.predict(history_df, forecast_origin)`, historical `timestamp` and `cnt` strictly `< forecast_origin` (28 trailing days for full rolling baseline coverage, plus day-level calendar reference); or precomputed `data/processed/*_features.parquet`.
- **Dependencies:** `lightgbm==4.7.0`, `scikit-learn==1.9.1`, `joblib==1.6.0`, `pandas==2.3.3`, `numpy==2.5.5`, `pyarrow==26.0.1`.
- **Expected reproducibility:** Exact (`max_abs_diff = 0.0` across all 672 validation and 672 test forecasts; `pred_contrib=True` sums within `2.50e-12`).
- **Limitations:** Tested on Windows 11 / Python 3.14.5 (`pandas<3.0` required due to Windows Application Control policy on `pandas 3.1.2`); cross-major-version `lightgbm`/`scikit-learn` upgrades could invalidate pickled trees.

### C. State-Space Holt-Winters (`src/models/holt_winters.py`)
- **What is persisted:** Configuration (`trend="add"`, `damped_trend=False`, `seasonal="add"`, `seasonal_periods=168`, `history_window_days=42`, `min_history_hours=336`, `min_non_missing_observations=168`) and MLE-estimated smoothing parameters in `artifacts/metrics/holt_winters_{validation,test}.json` (`model_info.learned_parameters`). `HoltWintersForecaster.save()` also supports portable `joblib` payload serialization with full `float64` `learned_params`.
- **What is reconstructed:** `reconstruct_holt_winters_from_metrics_json("artifacts/metrics/holt_winters_validation.json", history_df, forecast_origin)` reconstructs the model, builds a `NaN`-preserving `1h` grid over the trailing 42 days strictly `< forecast_origin`, computes `nanmean`-based initial states (`initialization_method="known"`), and filters the Kalman state vector up to `origin - 1h`.
- **Required input history:** At least `336` hours (`2 * 168`) and `168` non-missing observations strictly `< forecast_origin` (up to `42` trailing days = `1,008` hours).
- **Dependencies:** `statsmodels==0.14.5` (pinned for Windows Application Control compatibility on Python 3.14.5), `pandas`, `numpy`, `scipy`, `joblib`.
- **Expected reproducibility:**
  - From existing 6-decimal `holt_winters_validation.json`: `max_abs_diff <= 0.00058` (`0.000408` val, `0.000579` test across the 6 audited origins).
  - From updated `get_model_info()` with full IEEE-754 `float64` precision: **`max_abs_diff = 0.0`**, **`mean_abs_diff = 0.0`**.
- **Limitations:** Requires ~4–5s per origin on CPU to run the 170-state Kalman filter; unconstrained additive forecasts can dip below zero on low-demand overnight hours (handled downstream by `src/utils/display.py`).

---

## 3. Clean-Process Verification Command (Windows PowerShell)

```powershell
.\.venv\Scripts\python.exe -c "import pandas as pd; from src.models.seasonal_naive import SeasonalNaiveForecaster; from src.models.lightgbm_model import LightGBMForecaster; from src.models.holt_winters import reconstruct_holt_winters_from_metrics_json; hist = pd.concat([pd.read_parquet('data/processed/train.parquet'), pd.read_parquet('data/processed/validation.parquet')], ignore_index=True); origin = pd.Timestamp('2012-11-14 00:00:00'); print('SN:', len(SeasonalNaiveForecaster(168).fit(hist.loc[hist['timestamp'] < origin]).predict(origin))); print('LGB:', len(LightGBMForecaster.load('artifacts/models/lightgbm_model.joblib').predict(hist, origin))); print('HW:', len(reconstruct_holt_winters_from_metrics_json('artifacts/metrics/holt_winters_validation.json', hist, origin).predict(origin)))"
```
