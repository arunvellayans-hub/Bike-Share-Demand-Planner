# Demo Video Walkthrough Script (3–5 Minutes)

**Target Length:** ~4 minutes | **Format:** Screen recording of the local Streamlit app (`http://localhost:8501`) with voiceover.

## 0:00 – 0:35 | Introduction & Scope
- Show the **Daily Planning** page on default date `2012-12-12` (`LightGBM (Selected)`).
- Explain the operational problem: day-ahead (24-hour) system-wide hourly bike-share demand planning from `00:00` midnight origins using the UCI Bike Sharing dataset.
- Point out the **Aggregate Holdout Performance** strip (`MAE 40.73`, `RMSE 65.29`, `670 / 672` evaluated actual hours, `672 / 672` forecast hours, `99.7%` coverage), noting that aggregate holdout metrics are evaluated on raw predictions while hourly charts/tables apply zero-flooring for display.

## 0:35 – 1:30 | Daily Planning Walkthrough (`2012-12-12` LightGBM)
- Walk through the three primary KPIs (**Predicted Daily Demand**, **Actual Daily Demand**, **Highest Predicted Hour**) and the hourly demand chart (predicted vs. actual vs. comparable historical mean + shaded peak windows).
- Scroll to **Predicted Peak Hours** (`08:00`, `17:00`, `18:00` commute peaks).
- Show **Forecast Explanation**:
  - Highlight the plain-language summary separating **Historical demand comparison** (`12`-day comparable average) from **Model attribution comparison** (native TreeSHAP relative to LightGBM's internal training baseline).
  - Open the technical expander to show raw vs. display predictions and `0.0` TreeSHAP reconciliation error.

## 1:30 – 2:25 | Model Switching & Missing/Partial Data Handling
- Switch **Forecasting Model** to **Seasonal Naive** (`2012-12-12`): note the Holdout strip updates (`MAE 63.06`, `RMSE 110.35`, `99.4%` coverage) while the explanation switches to `168`-hour lagged observations.
- Switch **Forecast Date** to `2012-11-06` (Validation, post-Hurricane Sandy lag gap): show `11/24 hrs` prediction coverage, `NaN` gaps preserved (never zero-filled), and **matched-hours-only** comparable baseline (`matched 11/24 hrs`).
- Switch to `2012-12-25` (Christmas Holdout) with **LightGBM**: show `23/24 hrs` actual coverage (missing `03:00` actual preserved) and the `Less reliable` holiday warning.

## 2:25 – 3:25 | Model Performance & Selection Discipline
- Navigate to **Model Performance**:
  - Show validation-first model selection (`LightGBM Config C` selected strictly on validation `50.13` common-subset MAE, `38.38%` better than Seasonal Naive, `>400x` faster than rolling Holt-Winters).
  - Show holdout test comparison (`40.73` MAE vs. `59.27` Holt-Winters and `63.06` Seasonal Naive) and per-day MAE across all `56` dates.

## 3:25 – 4:15 | Trust & Methodology (Leakage, Perturbation & Limitations)
- Navigate to **Trust & Methodology**:
  - Emphasize the strict `timestamp < 00:00` cutoff and exclusion of `casual`, `registered`, and future weather (`weathersit`, `temp`, `hum`, `windspeed`).
  - Point out the perturbation sensitivity checks (confirming LightGBM and Seasonal Naive respond directionally while tree-split interactions remain mathematical attributions, not causal proof) and the `15` verified SHA-256 frozen artifacts.
  - Conclude with honest limitations (point estimates without prediction intervals, higher error during severe weather, and historical scope ending `2012-12-31`).
