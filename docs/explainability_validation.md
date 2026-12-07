# Explainability Engine Validation Report (Task 8)

**Explanation Version:** `1.0.0`  
**Generated Artifacts:** `artifacts/explanations/{lightgbm,seasonal_naive,holt_winters}/{YYYY-MM-DD}.json`

---

## 1. Architecture Summary

- **[comparable_days.py](file:///c:/Users/arun%20sv/OneDrive/Desktop/Bike-Share-Demand-Planner/src/explainability/comparable_days.py):** Matches complete 24-hour historical days strictly `< forecast_origin` using a 4-tier calendar fallback hierarchy (`exact_calendar_match` -> `same_holiday_and_weekend` -> `same_weekend_status` -> `all_prior_complete_days`).
- **[model_adapters.py](file:///c:/Users/arun%20sv/OneDrive/Desktop/Bike-Share-Demand-Planner/src/explainability/model_adapters.py):**
  - `LightGBMExplanationAdapter`: Extracts native `pred_contrib=True` TreeSHAP attributions, enforces bias + feature reconciliation against predictions, and maps technical predictors to plain-language domain labels.
  - `SeasonalNaiveExplanationAdapter`: Explains each forecast directly from the observed `t - 168h` demand (or explicitly reports unavailable baseline hours).
  - `HoltWintersExplanationAdapter`: Extracts exact filtered state-space components (`level`, `trend` only when fitted, `damping` only when fitted, and `seasonal.L{168-h}`) and verifies exact additive reconciliation.
- **[reliability.py](file:///c:/Users/arun%20sv/OneDrive/Desktop/Bike-Share-Demand-Planner/src/explainability/reliability.py):** Produces non-interval operational warnings (`"Normal reliability"` vs `"Less reliable"`) for public holidays, rare calendar matches, missing historical features, unavailable baseline hours, recent 7-day outages, elevated volatility, and unconstrained negative raw predictions.
- **[templates.py](file:///c:/Users/arun%20sv/OneDrive/Desktop/Bike-Share-Demand-Planner/src/explainability/templates.py):** Offline deterministic natural-language templates with regex enforcement (`validate_operator_text`) blocking technical feature identifiers (`lag_168`, `hum`, `temp`, `cnt`, etc.).

---

## 2. Normal-Day Demonstration (`2012-12-12` — Non-Holiday Weekday, Full History)

- **Comparable Baseline (`exact_calendar_match`, 12 complete prior days):** Reference daily total = `5,292.25` rentals (`08:00` avg `606.0`, `17:00` avg `581.92`, `18:00` avg `538.92`).

### LightGBM (`Config C`)
- **Facts:** Predicted total `4,775.53` (`-516.72`, `-9.8%` vs comparable); TreeSHAP max reconciliation error `0.0`; top daily drivers: `time of year (-416.08)`, `last week's ridership at the same hour (+294.74)`, `recent 28-day baseline ridership (+289.87)`; reliability: `Normal reliability`.
- **Operator Summary:** *"For 2012-12-12, LightGBM forecasts 4,776 total bike rentals. This is lower than the 12-day comparable historical average of 5,292 rentals (difference: -517 rentals, -9.8%). Strongest upward model drivers relative to the baseline: last week's ridership at the same hour (+295 rentals); recent 28-day baseline ridership at this hour (+290 rentals). Strongest downward model drivers relative to the baseline: time of year (-416 rentals); day-of-week schedule (-52 rentals). Reliability assessment: Normal reliability. Complete recent weekly history and sufficient comparable historical days support normal forecast reliability."*
- **Top Peak #1 (`08:00`):** *"Peak #1 at 08:00: expected demand is 650 rentals. Comparable historical days average 606 rentals at 08:00 (+44 rentals). Key LightGBM drivers: upward contributions from last week's ridership at the same hour (+278), recent 28-day baseline ridership at this hour (+116)."*

### Seasonal Naive (`168h`)
- **Facts:** Predicted total `5,729.0` across `24` available hours copying `2012-12-05` (`+436.75`, `+8.3%` vs comparable); `Normal reliability`.
- **Operator Summary:** *"For 2012-12-12, the Seasonal Naive baseline forecasts 5,729 rentals across 24 available hours by copying the observed hourly ridership from 7 days earlier (2012-12-05). Across 12 comparable historical day(s), average daily demand is 5,292 rentals (difference: +437 rentals, +8.3%). Reliability assessment: Normal reliability. Complete recent weekly history and sufficient comparable historical days support normal forecast reliability."*

### Holt-Winters (`Config A`: Additive Trend + 168h Seasonal)
- **Facts:** Predicted total `4,542.30` (`-749.95`, `-14.2%` vs comparable); exact component reconciliation (`0.0`): 24h baseline level `4,334.44`, weekly seasonal `+215.17`, linear trend `-7.31`; reliability: `Less reliable` (`4` negative overnight raw predictions).
- **Operator Summary:** *"For 2012-12-12, Holt-Winters forecasts 4,542 total rentals. This is lower than the 12-day comparable average of 5,292 rentals (difference: -750 rentals, -14.2%). The state-space forecast combines an estimated baseline level of 4,334 rentals over 24 hours, and a net weekly seasonal adjustment of +215 rentals, and a linear trend contribution of -7 rentals. Reliability assessment: Less reliable. holt_winters produced 4 slightly negative overnight raw prediction(s) because the unconstrained additive output is not clipped at zero."*

---

## 3. Unusual-Day Demonstrations (`2012-11-06` Post-Sandy Outage & `2012-11-22` Thanksgiving)

### `2012-11-06` — 7 Days After Hurricane Sandy (`13` Missing Observations on `2012-10-30`)
- **Seasonal Naive:** Only `11` of `24` hours forecastable (`1,096` rentals across `13:00..23:00`); `13` hours (`00:00..12:00`) are `null` / `prediction_available: false`. Reliability: `Less reliable` (`13 of 24 forecast hours have unavailable predictions...`, `13 hourly observations are missing in the preceding 7 days...`).
- **LightGBM:** Forecasts `5,546.03` rentals (`-1,126.64`, `-16.9%` vs `6,672.67` comparable), reconciling `0.0` with `recent 28-day baseline (+1,564.17)` offsetting depressed `last week's ridership (-1,183.64)`. Reliability: `Less reliable` (`13` missing feature cells, `13` missing recent hours, `2` negative overnight values, elevated 7-day CV >= 45%).
- **Holt-Winters:** Forecasts `4,951.76` rentals (`-1,720.91`, `-25.8%`), decomposing into `5,629.33` level, `-643.96` seasonal, `-33.61` trend. Reliability: `Less reliable` (`13` missing recent hours, `6` negative overnight predictions).

### `2012-11-22` — Thanksgiving Public Holiday (`is_holiday = 1`)
- **LightGBM:** Uses fallback tier `same_holiday_and_weekend` (`12` prior weekday holidays from `2011-07-04` to `2012-11-12`, ref `4,939.08`). Forecasts `4,422.35` (`-516.73`, `-10.5%`), attributing `-168.79` directly to `public holiday status`. Reliability: `Less reliable` (`holiday`, `rare_calendar_combination`).

---

## 4. Limitations & Validation Scope Note

- **Controlled faithfulness checks deferred:** Unit tests verify exact TreeSHAP/state-space algebraic reconciliation, leakage isolation, text sanitization, and deterministic repeatability. Controlled feature-perturbation / monotonic direction faithfulness checks are explicitly scoped for separate validation rather than claimed complete by unit tests alone.
- **Qualitative reliability warnings:** Reliability labels (`Normal reliability` / `Less reliable`) are operational warnings, not calibrated prediction intervals.
- **No weather explanation drivers:** Because forecast-time weather inputs are excluded to prevent future leakage, weather-induced ridership anomalies appear only indirectly via recent demand lags.
