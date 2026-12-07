# Bike-Share Demand Planner — Technical Project Summary

## Overview
The Bike-Share Demand Planner is an offline forecasting and operational decision-support prototype that predicts system-wide hourly bike rentals 24 hours ahead from daily midnight (`00:00`) origins. Built in Python with LightGBM, Statsmodels, Plotly, and Streamlit, it pairs leakage-safe time-series forecasting with model-specific plain-language explanations for daily staffing and rebalancing planning.

## Problem Statement and Scope
Bike-share operators face sharp diurnal demand peaks during morning and evening commutes, alongside weather, holiday, and day-of-week shifts. Without advance visibility into daily demand volume and peak hours, teams risk under-staffing busy corridors or misallocating rebalancing effort. This prototype forecasts **system-wide hourly rentals** (`cnt`) over a **24-hour horizon** (`00:00`–`23:00`) across a **28-day holdout test period** (`2012-12-04` to `2012-12-31`) as a historical simulation. Station-level demand, live streaming ingestion, and automated fleet redistribution optimization are explicitly outside scope.

## Dataset and Preparation
The system uses the UCI Bike Sharing hourly dataset (`data/raw/hour.csv`), spanning `2011-01-01` through `2012-12-31`. Raw records (`17,379` rows) are reindexed onto a complete `17,544`-hour calendar grid. The `165` missing timestamps (including Hurricane Sandy outages) are preserved as `NaN` rather than imputed as zero demand. Data is split strictly chronologically into **Training** (`2011-01-01`–`2012-11-05`, `16,015` non-missing feature rows), **Validation** (`2012-11-06`–`2012-12-03`, `28` origins / `672` targets), and **Holdout Test** (`2012-12-04`–`2012-12-31`, `28` origins / `672` targets). Post-hoc breakdowns (`casual`, `registered`) and observed-only weather columns (`temp`, `atemp`, `hum`, `windspeed`, `weathersit`) are excluded because future hourly weather forecasts are unavailable at the `00:00` origin.

## Forecasting Methodology and Experimental Design
Three distinct model families were evaluated on rolling 24-hour forecasts from daily midnight origins, using only data strictly prior to `00:00` (`t < origin`) plus future-known calendar attributes:
1. **Seasonal Naive (`period = 168h`)**: Repeats observed ridership from the exact same hour 7 days earlier, returning `Unavailable` (`NaN`) when that lag is missing.
2. **LightGBM**: Gradient-boosted trees trained on `14` features (`8` calendar attributes + `lag_24`, `lag_48`, `lag_168`, `7`-day and `28`-day same-hour rolling means, and `7`-day same-hour standard deviation). Three configurations (`Config A/B/C`) were tuned strictly on validation.
3. **Holt-Winters**: Additive state-space exponential smoothing (`seasonal_periods = 168`) refit on a rolling `42`-day (`1,008`-hour) window using a `NaN`-preserving Kalman filter, tuned across three trend/damping configurations (`Config A/B/C`) on validation.

## Model Selection and Results
Model selection was frozen **strictly on validation results** prior to holdout test evaluation. **LightGBM Config C** (`300` trees, learning rate `0.05`, `31` leaves, `min_child_samples = 30`) won on the validation common subset (`n = 656` aligned hours): **50.13 MAE** (`49.72` full), reducing error by **38.38%** over Seasonal Naive (`81.35`) and **20.16%** over Holt-Winters (`62.78`), with `100%` prediction coverage and `<0.5s` validation runtime versus `214.41s` for rolling Holt-Winters.

| Model | Test MAE | Test RMSE | Test Peak-Hour MAE | Pred Coverage | Runtime (s) |
|---|---:|---:|---:|---:|---:|
| Seasonal Naive (`168h` lag) | 63.06 | 110.35 | 116.94 | 99.70% | 0.07 |
| **LightGBM (`Config C`, Selected)** | **40.73** | **65.29** | **80.53** | **100.00%** | **0.01** |
| Holt-Winters (`Config A`) | 59.27 | 102.18 | 90.74 | 100.00% | 249.81 |

*Metrics above reflect full evaluable test coverage (`n = 670` for LightGBM/Holt-Winters; `n = 668` for Seasonal Naive; common-subset test MAE: `40.84` vs. `63.06` Naive, `59.41` Holt-Winters). MAE is mean absolute error, RMSE is root mean squared error, and Peak-Hour MAE covers `08:00`, `17:00`, and `18:00`. LightGBM test runtime (`0.01s`) is inference-only; Holt-Winters runtime (`249.81s`) includes rolling per-origin fitting and forecasting.*

## Explainability, Trustworthiness, and Application
Each model uses an explanation faithful to its structure: native TreeSHAP (`pred_contrib=True`) for LightGBM (`2.50e-12` max reconciliation error against raw predictions across all `56` dates), 7-day-lag reference attribution for Seasonal Naive, and additive level/trend/seasonal decomposition for Holt-Winters. Daily totals are benchmarked against comparable historical days (using exact matching available hours on partial forecast days) separately from LightGBM's internal training baseline, top three peak hours are ranked on non-negative display predictions (`max(0, raw)`), and perturbation tests verify input sensitivity while acknowledging nonlinear tree-split interactions. A three-page offline Streamlit application (**Daily Planning**, **Model Performance**, **Trust & Methodology**) presents forecasts, an aggregate holdout performance strip, missing-hour gaps, raw-vs-display disclosures, rule-based reliability flags, and clearly labeled operational heuristics.

## Limitations and Conclusion
This prototype operates on historical data ending `2012-12-31`, excludes future weather forecasts (retrospective analysis shows severe-weather MAE roughly doubles to `90.56` vs. `35.01` ordinary weather on test), does not provide calibrated prediction intervals, and does not model station-level inventory or routing. Overall, it demonstrates disciplined end-to-end ML engineering: strict temporal leakage prevention, honest coverage-aware evaluation, model-faithful explainability, and a transparent operational interface backed by `67` automated tests and verified frozen artifacts.
