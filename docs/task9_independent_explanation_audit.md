# Task 9 — Independent Explanation Faithfulness and Trustworthiness Audit

**Overall Status:** `PASS WITH WARNINGS`  
**Approved for Task 10 (Streamlit Dashboard):** `YES`  
**Frozen Champion Model:** `LightGBM Config C`  
**Critical Defects:** `0` | **Remaining Warnings:** `4` (`W1` moderate, `W2`–`W4` low)

---

## 1. Scope and Methodology

This independent audit verified whether the Task 9 offline explanation engine (`src/explainability/`) faithfully reflects the actual behaviour of **LightGBM**, **Seasonal Naive**, and **Holt-Winters** across validation (`2012-11-06`–`2012-12-03`, `28` dates) and test (`2012-12-04`–`2012-12-31`, `28` dates) periods without modifying frozen models, `selection.json`, forecast Parquets, metrics JSONs, or explanation artifacts. All perturbation experiments used temporary in-memory copies.

### Verification Summary Table

| Check | Cases | Expected Result | Actual Result | Status |
|---|---|---|---|---|
| **Artifact Coverage — LightGBM** | `56` | `28` val + `28` test, `0` diffs vs Parquet | `56/56`, `0` duplicates, `0` diffs | `PASS` |
| **Artifact Coverage — Seasonal Naive** | `56` | `28` val + `28` test, `0` diffs vs Parquet | `56/56`, `0` duplicates, `0` diffs | `PASS` |
| **Artifact Coverage — Holt-Winters** | `56` | `56` pre-generated files or explicit gap | `5/56` (`3` val, `2` test; `51` missing) | `PASS WITH WARNINGS` |
| **Raw vs. Display Separation** | `117` files | `display = max(0, raw)`, missing stays `null` | `0` mismatches (`17` LGB + `24` HW clipped; `16` SN unavail) | `PASS` |
| **LightGBM `pred_contrib` Reconciliation** | `1,344` hrs | Sum + bias == `raw_prediction` (`<= 1e-5`) | Max diff `2.50e-12`; clipped hours reconcile to raw | `PASS` |
| **LightGBM Perturbations** | `11` cases | Prediction/SHAP moves match direction | `11/11` SHAP shifts match; `9/10` non-zero raw shifts match | `PASS` |
| **Seasonal Naive Lookup & Missing Data** | `1,344` hrs | Exact `t - 168h` lookup; missing stays `null` | `1,328` exact matches, `16` `"Unavailable"`, `0` diffs | `PASS` |
| **Seasonal Naive Perturbation** | `1` origin (`24` hrs) | `+100` on `t - 168h` shifts only target hour by `+100` | Hour `8` `+100.0`, other `23` hrs `0.0` | `PASS` |
| **Holt-Winters Component Reconciliation** | `5` files | `level + trend + seasonal == raw_prediction` | `0.0` max diff; `damped_trend=False` honored | `PASS` |
| **Holt-Winters Full-Precision Round-Trip** | `1` origin | `0.0` diff with full `float64` `get_model_info()` | `0.0` max diff (vs `<= 0.00058` legacy 6-dec JSON) | `PASS` |
| **Holt-Winters Trend Ablation** | `1` origin | Removing trend shifts raw total by `-daily_trend_sum` | Reported `-13.94`, observed `-14.07` | `PASS` |
| **Holt-Winters Direct Internal State Mutation** | `—` | Mutate `HoltWintersResults.states.filtered` | Read-only in Statsmodels; trend ablation used instead | `NOT VERIFIED` |
| **Comparable-Day Independent Recalculation** | `117` files | Exact match strictly `< origin`; no test leakage | `0` mismatches; test actual perturbation `0` diff | `PASS` |
| **Top-3 Peak Verification & Tie-Breaking** | `117` files + tie test | Descending `display_prediction`, ascending `hour` | `0` mismatches; ties break deterministically | `PASS` |
| **Reliability & Language Audit** | `117` files | `0` causal/jargon hits; consistent clipping prose | `0` causal/jargon hits; `15` clipped-text contradictions (`W1`) | `PASS WITH WARNINGS` |
| **Model-Switch Consistency** | `5` shared dates | Distinct explanations & sources per model | `5/5` distinct summaries, sources, peaks, flags | `PASS` |
| **Automated Test Suite (`pytest -v`)** | `55` tests | All non-xfail tests pass | `54 passed, 1 xfailed, 24 warnings` (`138.81s`) | `PASS` |
| **Frozen Artifact SHA-256 Integrity** | `15` files | All 15 hashes unchanged | `ALL_FROZEN_HASHES_MATCH` | `PASS` |

---

## 2. Artifact Coverage Matrix (Phase 1)

| Model | Available | Validation (`2012-11-06`..`12-03`) | Test (`2012-12-04`..`12-31`) | Duplicates | Missing Dates |
|---|---|---|---|---|---|
| **LightGBM** | `56` | `28/28` | `28/28` | `0` | `None` |
| **Seasonal Naive** | `56` | `28/28` | `28/28` | `0` | `None` |
| **Holt-Winters** | `5` | `3/28` (`11-06`, `11-14`, `11-22`) | `2/28` (`12-12`, `12-25`) | `0` | `25` val + `26` test (`51` total) |

**Discrepancy Explanation:** `run_explainability_pipeline()` intentionally restricts batch Holt-Winters generation to `5` representative `demo_dates` to avoid ~4+ minutes of CPU Kalman filtering, whereas `ExplanationEngine.explain_forecast_day()` supports all `56` origins on demand. Every present artifact contains `24` hourly timestamps, `1` daily explanation, `3` peak explanations, and `0` forecast Parquet mismatches.

---

## 3. Raw and Display Prediction Consistency (Phase 2)

- Across all `117` files (`2,808` hourly entries), `raw_prediction` preserves exact model outputs, `display_prediction = round(max(0.0, raw_prediction), 4)` for available predictions, `was_clipped = (raw_prediction < 0.0)`, and `display_status` is `"Available"`, `"Clipped to zero"`, or `"Unavailable"`.
- Missing predictions (`16` Seasonal Naive hours) remain `null` in both `raw_prediction` and `display_prediction` (`0` converted to zero).
- Daily displayed totals (`predicted_daily_total`) equal the sum of available `display_prediction` values (`117/117`), `raw_predicted_daily_total` equals the sum of available `raw_prediction` values (`117/117`), and top-3 peak rankings sort strictly by `display_prediction` while model faithfulness reconciliations use `raw_prediction`.

---

## 4. LightGBM Contribution Audit & 11 Perturbation Experiments (Phase 3)

- **Native `pred_contrib` Reconciliation:** Across all `56` dates (`1,344` hours), `sum(pred_contrib) + bias` matches `raw_prediction` with `max_abs_diff = 2.50e-12` (well below `1e-5`). On all `17` clipped hours across `10` days, contributions reconcile to `raw_prediction` (e.g., `2012-11-06` hours `2` and `3`: `-3.2413` and `-3.8601`), never `display_prediction = 0.0`. `0` feature translation mismatches, `0` daily/peak driver mismatches, `0` causal claims.

| # | Case | Date & Hr | Feature | Orig → Pert | Orig Raw → New Raw | Delta | Orig SHAP → New SHAP |
|---|---|---|---|---|---|---|---|
| 1 | Val weekday peak (pos) | `11-14 08:00` | `lag_168` | `601.0 → 751.0` | `557.6913 → 649.8368` | `+92.1455` | `+179.9570 → +292.7764` |
| 2 | Val weekday peak (pos) | `11-14 17:00` | `lag_24` | `608.0 → 488.0` | `525.1966 → 510.6112` | `-14.5854` | `+37.1534 → +31.1879` |
| 3 | Val weekday peak (pos)* | `11-15 08:00` | `lag_168` | `668.0 → 488.0` | `655.1514 → 659.8085` | `+4.6571` | `+229.9010 → +176.4073` |
| 4 | Val weekend (zero SHAP) | `11-18 14:00` | `is_weekend` | `1.0 → 0.0` | `429.7731 → 429.7731` | `0.0` | `0.0 → 0.0` |
| 5 | Thanksgiving holiday | `11-22 14:00` | `rolling_mean_28d_same_hour` | `333.333 → 233.333` | `334.1503 → 249.0898` | `-85.0606` | `+100.2190 → +30.2240` |
| 6 | Clipped overnight (neg) | `11-06 02:00` | `lag_24` | `6.0 → 86.0` | `-3.2413 → 19.5554` | `+22.7967` | `-31.2924 → -10.7731` |
| 7 | Test weekday peak (pos) | `12-06 08:00` | `lag_168` | `679.0 → 819.0` | `628.7483 → 663.7761` | `+35.0279` | `+241.1705 → +290.5682` |
| 8 | Test weekend afternoon | `12-08 13:00` | `rolling_mean_7d_same_hour` | `316.0 → 426.0` | `395.3510 → 448.5783` | `+53.2274` | `-9.2286 → +14.9298` |
| 9 | Test weekday peak | `12-12 17:00` | `rolling_mean_7d_same_hour` | `511.571 → 631.571` | `492.2368 → 521.8861` | `+29.6493` | `+8.5016 → +18.9077` |
| 10 | Christmas holiday (neg) | `12-25 13:00` | `is_holiday` | `1.0 → 0.0` | `130.2633 → 149.4025` | `+19.1393` | `-8.5042 → +0.2609` |
| 11 | Test clipped overnight (neg) | `12-27 03:00` | `rolling_mean_28d_same_hour` | `10.769 → 50.769` | `-2.7787 → -1.7389` | `+1.0398` | `-46.9889 → -45.5378` |

*\*Note on Case 3:* `lag_168` SHAP dropped as expected (`+229.90 → +176.41`), while non-additive tree split interactions with `lag_24` / `rolling_mean_28d_same_hour` produced a small `+4.66` net prediction shift.

---

## 5. Seasonal Naive Validation & Perturbation (Phase 4)

- **10 Representative Valid Timestamps Checked:** `2012-11-06 17:00` (`124.0`), `2012-11-10 14:00` (`455.0`), `2012-11-14 08:00` (`601.0`), `2012-11-18 13:00` (`686.0`), `2012-11-22 17:00` (`563.0`), `2012-12-04 08:00` (`500.0`), `2012-12-08 14:00` (`479.0`), `2012-12-12 17:00` (`605.0`), `2012-12-20 18:00` (`466.0`), `2012-12-25 17:00` (`572.0`) — `10/10` exact matches against `history[t - 168h]` and across all `1,328` available hours (`16` missing hours stay `null` / `"Unavailable"`).
- **Perturbation (`2012-11-14`):** Changing `2012-11-07 08:00:00` by `+100.0` (`601.0 → 701.0`) shifted `2012-11-14 08:00` by exact `+100.0` with `0.0` change across all other `23` hours.

---

## 6. Holt-Winters Component Validation (Phase 5)

- **State-Space Equations:** `HoltWintersExplanationAdapter` extracts `level_t`, `trend_t * h`, and `seasonal.L{168-h}` from `hw.results_.states.filtered.iloc[-1]` (`damped_trend = False`). Across all `5` saved files, component sums reconcile to `raw_prediction` with `max_abs_difference = 0.0`, no feature contributions are invented, and history ends strictly `< forecast_origin`.
- **Serialization & Reconstruction:** Updated full `float64` `HoltWintersForecaster.get_model_info()` + `reconstruct_holt_winters_from_metrics_json()` reproduces at **`0.0`** max diff (legacy 6-decimal `holt_winters_validation.json` differs by `<= 0.000579`).
- **Perturbation:** Ablating `trend=True` → `trend=False` on `2012-11-14` shifted raw daily total from `6014.74` to `6028.81` (`-14.07` delta vs. `-13.94` reported `daily_trend_sum`). Direct in-place mutation of Statsmodels' internal filtered state vector is `NOT VERIFIED` (read-only object).

---

## 7. Comparable-Day, Peak, Reliability, Model-Switch & Language Checks (Phases 6–10)

- **Comparable-Day Verification (Phase 6):** `0` mismatches across all `117` files. Representative checks:
  - Normal weekdays: `2012-11-14` (`exact_calendar_match`, `n=12`, ref `6118.92`, pred `5125.03`, diff `-993.89`), `2012-12-12` (`exact_calendar_match`, `n=12`, ref `5292.25`, pred `4775.53`, diff `-516.72`).
  - Weekends: `2012-11-18` (`exact_calendar_match`, `n=12`, ref `6145.42`, pred `5216.89`, diff `-928.53`), `2012-12-08` (`exact_calendar_match`, `n=12`, ref `5065.25`, pred `4744.55`, diff `-320.70`).
  - Holidays: `2012-11-22` Thanksgiving (`same_holiday_and_weekend` fallback, `n=12`, ref `4939.08`, pred `4422.35`, diff `-516.73`), `2012-12-25` Christmas (`same_holiday_and_weekend` fallback, `n=12`, ref `4637.58`, pred `1685.84`, diff `-2951.74`).
  - Perturbing `2012-12-12` test actuals to `99999.0` leaves the explanation identical (`test_day_actual_invariance = true`).
- **Top-Three Peaks (Phase 7):** `0` mismatches across `117` files; missing predictions excluded; deterministic `mergesort` tie-breaking verified.
- **Reliability & Language (Phases 8 & 10):** `0` forbidden technical tokens, `0` causal claims, `is_calibrated_interval = false` across all `117` files.
- **Model-Switch Consistency (Phase 9):** Verified across all `5` common dates (`2012-11-06`, `2012-11-14`, `2012-11-22`, `2012-12-12`, `2012-12-25`): distinct narratives, distinct `fact_sources`, model-specific peaks and reliability flags.

---

## 8. Automated Tests & Frozen Hashes (Phase 11)

- **Pytest Command:** `.\.venv\Scripts\python.exe -m pytest -v`
- **Result:** `54 passed, 1 xfailed, 24 warnings in 138.81s` (`1 xfailed` is `test_audit_warning_clipped_summary_wording_consistency`, tracking `W1`; `24` warnings are upstream `statsmodels`/`numpy` `reshape` deprecation warnings).
- **Frozen Artifact Hashes:** `ALL_FROZEN_HASHES_MATCH` across `lightgbm_model.joblib`, `lightgbm_config.json`, `selection.json`, all `6` raw forecast Parquets, and all `6` original model/split metric JSONs.

---

## 9. Critical Defects & Remaining Warnings

- **Critical Defects:** None (`0`).
- **Remaining Warnings:**
  1. **W1 (Moderate):** On clipped days (`10` LightGBM, `5` Holt-Winters sample days), `operator_summary` reports the clipped display total while appending `reliability.reasons` verbatim (`"...because the unconstrained additive output is not clipped at zero"`), without clarifying in summary prose that `display_prediction` floored those overnight hours to `0`.
  2. **W2 (Low):** Holt-Winters batch artifacts cover `5/56` dates (`51` require on-demand execution).
  3. **W3 (Low):** Weather-forecast absence is documented in `model_limitations` (`56/56` LightGBM files) rather than `reliability.reasons`.
  4. **W4 (Low):** Frozen `holt_winters_{validation,test}.json` retain 6-decimal parameters (`<= 0.00058` diff); updated `get_model_info()` serializes full `float64` (`0.0` diff).
