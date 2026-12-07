# Seasonal Naive Baseline Methodology

## 1. Model Definition

The Seasonal Naive forecaster (`src/models/seasonal_naive.py`) is a deterministic, training-free baseline for 24-hour-ahead hourly bike-share demand forecasting from daily midnight origins (`00:00:00`).

For any target timestamp $t$ in the 24-hour horizon $[D\text{ 00:00}, \dots, D\text{ 23:00}]$, the prediction equals the observed rental count (`cnt`) from the exact same hour 7 calendar days (168 hours) earlier:

$$\hat{y}(t) = y(t - 168\text{ hours})$$

Because $t \ge D\text{ 00:00}$, $t - 168\text{h} \le (D - 7)\text{ 23:00} < D\text{ 00:00}$, guaranteeing that every lookup strictly precedes the forecast origin.

## 2. Information-Availability & Missing-Data Policy

- **Strict origin cutoff:** `predict(forecast_origin)` slices the stored historical target series strictly to `timestamp < forecast_origin` before performing lookups.
- **No leakage columns:** `casual`, `registered`, and future weather columns are never accessed.
- **Missing historical observations:** If $t - 168\text{h}$ is missing from the raw hourly timeline (for example, service outage hours during Hurricane Sandy on Oct 29–30, 2012), the model outputs `prediction = NaN` and `prediction_available = False`. It never fills gaps with `0` and never interpolates or forward-fills demand.
- **Post-prediction evaluation join:** `predict()` produces forecasts without actuals; `attach_actuals()` joins observed `cnt` separately after all predictions are generated.

## 3. Coverage-Aware Evaluation (`src/evaluation/metrics.py`)

Evaluation is performed via rolling-origin midnight backtesting over the validation period (28 days) and the final holdout test period (28 days) independently:

- **Prediction coverage:** `available_prediction_count / total_forecast_count`
- **Evaluation coverage:** `evaluable_count / total_forecast_count` (timestamps where both `prediction` and `actual` are valid)
- **MAE & RMSE:** Computed strictly over evaluable timestamps.
- **Peak-hour MAE:** Identifies the top 3 actual-demand hours per forecast day (`actual.notna()`) and computes MAE over the subset of those peak hours with valid predictions (`peak_hour_evaluable_count` out of `peak_hour_total_count`).
