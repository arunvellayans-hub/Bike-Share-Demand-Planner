# LightGBM Forecasting Model Documentation

## 1. Overview

`LightGBMForecaster` (`src/models/lightgbm_model.py`) wraps `lightgbm.LGBMRegressor` to forecast system-wide hourly bike-share rentals (`cnt`) across a 24-hour horizon (`00:00..23:00`) from each daily midnight forecast origin (`00:00:00`).

## 2. Features Used (14 Leakage-Safe Predictors)

Generated strictly prior to each forecast origin via `src/features/feature_pipeline.py`:
- **Calendar (8):** `hour`, `day_of_week`, `day_of_month`, `month`, `is_weekend`, `is_holiday`, `is_workingday`, `season`
- **Historical Demand (6, strictly `timestamp < forecast_origin`):** `lag_24`, `lag_48`, `lag_168`, `rolling_mean_7d_same_hour`, `rolling_mean_28d_same_hour`, `rolling_std_7d_same_hour`

Excluded by design: `cnt`, `casual`, `registered`, horizon weather observations (`weathersit`, `temp`, `atemp`, `hum`, `windspeed`), `instant`, and `dteday`.

## 3. Training & Leakage Verification Procedure

1. `verify_split_leakage_safety()` verifies chronological separation (`train < validation < test`) and runs `validate_feature_leakage()` across all origins before any model training begins.
2. Unavailable training target rows (`cnt = NaN`, 161 rows) are excluded from fitting, leaving **16,015** valid training examples across 674 daily origins (`2011-01-02` to `2012-11-05`).
3. Missing historical demand features (`NaN`) are retained and handled natively by LightGBM rather than zero-filled.
4. Training uses `random_state = 42` and `n_jobs = 1` for deterministic reproducibility.
5. `feature_names_in_` is persisted in exact training column order alongside `predict_contributions()` (`pred_contrib=True`) for downstream explainability.

## 4. Validation-Only Hyperparameter Tuning

All three configurations were trained on the training split and evaluated on the 28-day validation split (`2012-11-06` to `2012-12-03`, 672 forecast timestamps, 670 evaluable actuals). Test data was not passed to or inspected during tuning.

| Config | `n_estimators` | `learning_rate` | `num_leaves` | `max_depth` | `min_child_samples` | Val MAE | Val RMSE | Val Peak MAE | Runtime (s) | Selected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Config A | 200 | 0.05 | 15 | -1 | 20 | 53.99 | 83.70 | 117.67 | 0.246 | No |
| Config B | 400 | 0.03 | 15 | -1 | 30 | 52.63 | 81.82 | 114.00 | 0.440 | No |
| **Config C** | **300** | **0.05** | **31** | **-1** | **30** | **49.72** | **78.40** | **110.21** | **0.489** | **Yes** |

**Selected Configuration:** **Config C** (`n_estimators=300`, `learning_rate=0.05`, `num_leaves=31`, `max_depth=-1`, `min_child_samples=30`) achieved the lowest validation MAE (`49.72`), RMSE (`78.40`), and peak-hour MAE (`110.21`).

## 5. Limitations

- **Unclipped regression outputs:** Unconstrained `LGBMRegressor` predictions can occasionally fall slightly below zero on ultra-low-demand overnight hours (preserving exact additivity for `pred_contrib=True`).
- **No weather forecast inputs:** Because UCI provides observed weather rather than forecast-origin weather predictions, weather variables are excluded to prevent future leakage.
- **No refitting on validation:** The saved model (`artifacts/models/lightgbm_model.joblib`) is trained strictly on the training split (`2011-01-02` to `2012-11-05`) while using validation+prior-test target history as lag inputs at prediction time.
