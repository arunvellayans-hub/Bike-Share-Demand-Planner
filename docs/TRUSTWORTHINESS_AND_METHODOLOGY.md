# Trustworthiness and Methodology

## 1. Dataset and Historical Period
- **Source:** UCI Bike Sharing hourly dataset (`data/raw/hour.csv`).
- **Date Range:** `2011-01-01 00:00:00` to `2012-12-31 23:00:00`.
- **Target Variable:** Total hourly system-wide bike rentals (`cnt`).
- **Calendar Grid:** Reindexed onto all `17,544` expected hourly timestamps; `17,379` are observed and `165` are missing (`artifacts/data_audit_report.md`).

## 2. Forecast Origin, Horizon, and Chronological Splitting
- **Forecast Origin:** Daily midnight (`00:00:00`).
- **Forecast Horizon:** `24` consecutive hours (`00:00` through `23:00`).
- **Chronological Splits:**
  - **Training:** `2011-01-01` to `2012-11-05` (`16,200` grid hours, `16,039` observed; `16,015` non-missing feature rows used for LightGBM training).
  - **Validation:** `2012-11-06` to `2012-12-03` (`28` origins, `672` target hours, `670` observed actuals, `2` missing).
  - **Holdout Test:** `2012-12-04` to `2012-12-31` (`28` origins, `672` target hours, `670` observed actuals, `2` missing).
- **Why Chronological:** Random train/test splitting leaks future seasonal patterns and adjacent-hour demand autocorrelation into training, inflating accuracy artificially.

## 3. Leakage Prevention & Legitimate Forecast-Time Inputs
- **Causal Cutoff:** All historical demand features are computed strictly from observations with `timestamp < forecast_origin (00:00)`. Same-day actuals (`00:00`–`23:00`) are never used to predict any hour on that day.
- **Legitimate Inputs (`14` LightGBM features):**
  - *Future-known calendar (`8`):* `hour`, `day_of_week`, `day_of_month`, `month`, `is_weekend`, `is_holiday`, `is_workingday`, `season`.
  - *Past demand (`6`):* `lag_24`, `lag_48`, `lag_168`, `rolling_mean_7d_same_hour`, `rolling_mean_28d_same_hour`, `rolling_std_7d_same_hour`.
- **Excluded Variables:**
  - `casual` and `registered` are excluded because they are post-hoc decompositions summing to `cnt`.
  - Observed weather columns (`temp`, `atemp`, `hum`, `windspeed`, `weathersit`) are excluded because future hourly weather forecasts are not legitimately available in the dataset. We do **not** claim the system uses weather forecasts.

## 4. Missing Observations & Coverage Separation
- **Missing Timestamps (`165` hours):** Preserved as `NaN` (`missing_timestamp_policy: keep_nan`)—never zero-filled or interpolated.
- **Prediction Coverage:** Fraction of expected `672` hours with a valid model prediction (`LightGBM`: `100%` val/test; `Holt-Winters`: `100%` val/test; `Seasonal Naive`: `97.92%` val, `99.70%` test due to missing `t - 168h` lags).
- **Evaluation Coverage:** Fraction of expected `672` hours where both prediction and observed `cnt` are available (`LightGBM`/`Holt-Winters`: `99.70%` val/test; `Seasonal Naive`: `97.62%` val, `99.40%` test).
- **Partial Actuals in UI:** When a day has fewer than `24` observed actuals (e.g., `2012-12-25` missing `03:00`), the UI explicitly labels the observed sum as partial (`23/24 hrs`) and renders a gap on the chart.

## 5. Raw Predictions vs. Display Clipping
- Unconstrained regression (`LightGBM`) and additive state-space (`Holt-Winters`) can produce slightly negative overnight raw predictions (`17` hours across `10` days for LightGBM; `24` hours across the `5` audited Holt-Winters sample days).
- `src/utils/display.py` computes `display_prediction = max(0, raw_prediction)` for available predictions while leaving `NaN` as `Unavailable`.
- **Strict Separation:** Model accuracy metrics and explanation reconciliation always use `raw_prediction`; dashboard charts, daily totals, peak rankings, and operator recommendations use `display_prediction` with explicit clipping disclosures.

## 6. Model-Specific Explainability
Each model uses an explanation mechanism faithful to its structure (`src/explainability/model_adapters.py`):
- **LightGBM (`Config C`):** Native TreeSHAP (`pred_contrib=True`). Feature contributions + bias sum exactly to `raw_prediction` (max error `2.50e-12` across all `56` validation/test dates).
- **Seasonal Naive (`period = 168h`):** Explains each forecast strictly as a direct copy of observed demand `7` days earlier at the same hour, with missing prior hours reported as `Unavailable`.
- **Holt-Winters (`Config A`):** Additive state-space decomposition into filtered level, linear trend drift, and `168`-hour seasonal component (`0.0` reconciliation diff). Precomputed for `5` representative dates and computed deterministically in memory for the remaining `51` dates.
- **Shared Output Structure:** Every explanation compares the daily total against a comparable historical day reference (prior `120` days matching calendar profile), explains the top `3` predicted peak hours, and translates internal keys into plain operator language.

## 7. Perturbation Tests & Attribution vs. Causality
- **Verification (`artifacts/metrics/task9_independent_explanation_audit.json`):**
  - `11` LightGBM feature perturbation cases tested (normal, holiday, and clipped hours).
  - Seasonal Naive `+100` lag perturbation on `2012-11-14 08:00` shifted only that target hour by `+100.0` (`0.0` elsewhere).
  - Holt-Winters trend ablation on `2012-11-14` (`with_trend - without_trend = -14.07` vs. reported daily trend `-13.94`).
- **Preserved Limitation:** On `2012-11-15 08:00`, perturbing `lag_168` by `-180` reduced its TreeSHAP contribution (`229.90` → `176.41`) while raw prediction moved slightly upward (`655.15` → `659.81`, `+4.66`) due to nonlinear tree-split interactions across correlated lag features.
- **Attribution Is Not Causality:** Positive or negative contributions explain how the model mathematically allocated its prediction relative to its training baseline—they do **not** prove real-world causal effects.

## 8. Reliability, Operational Heuristics & Limitations
- **Reliability Badges:** Rule-based operational checks (lag/history completeness, holiday/sparse comparable days, clipped hours), **not** calibrated prediction intervals. Weather absence is documented uniformly under model limitations rather than marking every day unreliable.
- **Operational Recommendations:** Clearly badged as **Operational Heuristic (Non-Model Output)**—they provide staffing/rebalancing context derived from the display forecast and comparable baseline rather than a learned optimization output.
- **Scope Limitations:** Historical simulation ending `2012-12-31`; system-wide hourly totals only; no live streaming data, station-level forecasts, or fleet redistribution optimization.
