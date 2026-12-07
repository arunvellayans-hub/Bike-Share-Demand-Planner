# Explainability Trustworthiness & Faithfulness Audit

**Overall Audit Status:** `PASS WITH WARNINGS`  
**Approved for Task 10:** `YES` (with 4 non-blocking warnings documented below; 0 critical faithfulness, leakage, or reconciliation defects)

---

## 1. Audit Methodology & Scope

This independent audit validated all regenerated Task 8 explanation artifacts under `artifacts/explanations/` against raw model predictions, saved forecast Parquets, TreeSHAP contributions (`pred_contrib=True`), state-space Kalman components, historical `cnt` lookups, and frozen model artifacts—without retraining models, modifying `selection.json`, altering forecast Parquets, or regenerating explanation JSONs.

---

## 2. Artifact Coverage & Raw vs. Display Separation (Phase 1)

| Model | Total Files | Validation (28) | Test (28) | Missing Dates | Parquet Match |
|---|---|---|---|---|---|
| **LightGBM** | `56` | `28` | `28` | `0` | Exact (`0` diffs) |
| **Seasonal Naive** | `56` | `28` | `28` | `0` | Exact (`0` diffs) |
| **Holt-Winters** | `5` | `3` (`11-06`, `11-14`, `11-22`) | `2` (`12-12`, `12-25`) | `51` | Exact (`0` diffs) |

- **Why Holt-Winters has 5 files:** `run_explainability_pipeline()` intentionally restricts batch Holt-Winters generation to 5 representative `demo_dates` to avoid ~4+ minutes of CPU Kalman filtering across all 56 origins; `ExplanationEngine.explain_forecast_day()` supports all 56 dates on demand.
- **Raw vs. Display Separation:** Across all `117` audited JSON files, `display_prediction == round(max(0.0, raw_prediction), 4)`, `was_clipped == (raw_prediction < 0.0)`, and daily totals + top-3 peak rankings consistently use `display_prediction`.
- **Clipped & Unavailable Counts:** `17` clipped overnight hours across `10` LightGBM days, `24` clipped overnight hours across the `5` Holt-Winters sample days (`display_status: "Clipped to zero"`), and `16` unavailable hours across `4` Seasonal Naive days (`raw_prediction: null`, `display_prediction: null`, `display_status: "Unavailable"`).

---

## 3. LightGBM Faithfulness & Perturbations (Phase 2)

- **Native TreeSHAP Reconciliation:** Across all `56` dates (`1,344` hourly predictions), `sum(feature_contribs) + bias` matches `raw_prediction` with `max_abs_diff = 2.50e-12` (`0.0` in rounded JSON field). On all `17` clipped overnight hours (e.g., `2012-11-06` hours `2` and `3`: `-3.2413` and `-3.8601`), contributions reconcile strictly with `raw_prediction`, never `display_prediction = 0.0`.
- **Text & Feature Translation Alignment:** `0` daily driver mismatches and `0` peak driver mismatches across all `56` files.

### Perturbation Experiments (Temporary Copies, Model Sensitivity Only)

| Date & Hour | Feature Perturbed | Original → Perturbed | Orig Raw → New Raw | Delta | Orig SHAP → New SHAP |
|---|---|---|---|---|---|
| `2012-11-14 08:00` | `lag_168` | `601.0 → 751.0` | `557.6913 → 649.8368` | `+92.1455` | `+179.9570 → +292.7764` |
| `2012-11-14 17:00` | `lag_24` | `608.0 → 488.0` | `525.1966 → 510.6112` | `-14.5854` | `+37.1534 → +31.1879` |
| `2012-11-22 14:00` | `rolling_mean_28d_same_hour` | `333.333 → 233.333` | `334.1503 → 249.0898` | `-85.0606` | `+100.2190 → +30.2240` |
| `2012-12-12 17:00` | `rolling_mean_7d_same_hour` | `511.571 → 631.571` | `492.2368 → 521.8861` | `+29.6493` | `+8.5016 → +18.9077` |
| `2012-12-25 13:00` | `is_holiday` | `1.0 → 0.0` | `130.2633 → 149.4025` | `+19.1393` | `-8.5042 → +0.2609` |
| `2012-11-06 02:00` | `lag_24` | `6.0 → 86.0` | `-3.2413 → 19.5554` | `+22.7967` | `-31.2924 → -10.7731` |

---

## 4. Seasonal Naive Faithfulness & Perturbation (Phase 3)

- **Exact 168h Lookup:** Across `56` files (`1,328` available hours + `16` missing hours), `0` mismatches against `history[t - 168h]`. Every peak explanation cites the exact `YYYY-MM-DD HH:MM:SS` timestamp from 7 days prior. Missing observations (`13` on `2012-11-06`, `1` each on `2012-11-15`, `2012-12-06`, `2012-12-31`) remain `null` / `"Unavailable"`.
- **Perturbation Test (`2012-11-14`):** Adding `+100.0` to a temporary copy at `2012-11-07 08:00:00` (`601.0 → 701.0`) shifted `2012-11-14 08:00` by exact `+100.0`, left all other 23 hours at `0.0` delta, and updated the peak text to `701 rentals ... from 7 days earlier (2012-11-07 08:00:00)`.

---

## 5. Holt-Winters Faithfulness & Ablation (Phase 4)

- **State-Space Reconciliation:** Across all `5` saved artifacts, `level + trend + seasonal` reconciles to `raw_prediction` with `max_abs_difference = 0.0`, no damping factor is invented (`damped_trend = False`), and history ends strictly `< forecast_origin`.
- **Parameter Rounding & Full Precision:** Legacy 6-decimal JSON (`artifacts/metrics/holt_winters_validation.json`) causes `0.000408` (validation) / `0.000579` (test) max reproduction drift; updated full `float64` serialization via `HoltWintersForecaster.get_model_info()` + `reconstruct_holt_winters_from_metrics_json()` reproduces at **`0.0` max diff**.
- **Trend Ablation (`2012-11-14`):** Comparing `trend=True` vs. temporary `trend=False` model copy: reported `daily_trend_sum = -13.94`, `raw_total_with_trend = 6014.74`, `raw_total_without_trend = 6028.81`, observed delta `-14.07` (same direction and consistent magnitude).

---

## 6. Comparable Days, Top-3 Peaks, Reliability & Model Switching (Phases 5–8)

- **Comparable Days (Phase 5):** `0` mismatches across all `117` files (`44` `exact_calendar_match`, `12` `same_holiday_and_weekend` fallback on holidays/seasonal transitions; `min_comparable_days = 4` respected). Perturbing `2012-12-12` test actuals to `99999.0` leaves the `2012-12-12` explanation bit-for-bit identical (`test_day_actual_invariance = true`).
- **Top-3 Peaks (Phase 6):** `0` mismatches across all `117` files; sorted by `(-display_prediction, hour)` with `mergesort` deterministic tie-breaking verified.
- **Reliability & Language (Phase 7):** `0` forbidden technical tokens, `0` causal claim hits, and `is_calibrated_interval = false` across all `117` files.
  - LightGBM: `28` Normal / `28` Less reliable (`11` `missing_historical_features`, `1` `recent_outage_in_history`, `10` `negative_raw_prediction`, `19` `high_recent_volatility`, `3` `holiday`, `12` `rare_calendar_combination`).
  - Seasonal Naive: `40` Normal / `16` Less reliable.
  - Holt-Winters: `5` Less reliable (`negative_raw_prediction` on all `5` sample dates).
- **Model-Switch Consistency (Phase 8):** On all `5` shared dates (`2012-11-06`, `2012-11-14`, `2012-11-22`, `2012-12-12`, `2012-12-25`), all three models produce distinct `operator_summary` texts, model-specific `fact_sources`, and appropriate totals/peaks/flags.

---

## 7. Verified Warnings & Known Limitations

1. **W1 (Moderate — Clipped-Prediction Wording Contradiction):** On days with `clipped_hours_count > 0` (`10` LightGBM days, `5` Holt-Winters sample days), `operator_summary` reports the clipped positive display total while appending `reliability.reasons` verbatim (`"...because the unconstrained additive output is not clipped at zero"`), without explicitly noting in the summary prose that `display_prediction` floored those overnight hours to `0`. Automated `xfail(strict=True)` test added in [`tests/test_explanation_trust_audit.py`](file:///c:/Users/arun%20sv/OneDrive/Desktop/Bike-Share-Demand-Planner/tests/test_explanation_trust_audit.py).
2. **W2 (Low — Partial Holt-Winters Batch Coverage):** Only `5/56` Holt-Winters JSONs are pre-generated; `51` dates require on-demand execution.
3. **W3 (Low — Weather Limitation Placement):** Absence of weather inputs is documented in `model_limitations` (`56/56` LightGBM files) rather than `reliability.reasons`.
4. **W4 (Low — Legacy 6-Decimal Holt-Winters Metric JSONs):** Untouched frozen `artifacts/metrics/holt_winters_{validation,test}.json` retain 6-decimal parameters (`<= 0.00058` diff); newly serialized outputs use full `float64` (`0.0` diff).
