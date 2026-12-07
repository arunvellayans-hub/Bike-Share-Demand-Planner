# Final Model Comparison and Selection Report

**Evaluation Protocol Version:** `1.0.0`  
**Selected Champion Model:** `lightgbm` (`Config C`)  
**Frozen Artifact:** `artifacts/models/lightgbm_model.joblib`  
**Artifact SHA-256:** `sha256:629940d4c305da3cefb6158de3960ad8648754c0fba87061f563cb34f594b4ab`  

---

## 1. Selection Protocol & Strict Validation-Only Isolation

All three candidate models (`seasonal_naive`, `lightgbm`, `holt_winters`) were evaluated under the identical 24-hour midnight-origin protocol (`00:00..23:00` per forecast day) using saved forecast Parquet files (`artifacts/forecasts/*.parquet`). Metrics were independently recalculated directly from the underlying prediction rows (`src/evaluation/model_selection.py`), confirming zero duplicate timestamps, valid midnight origins, and exact agreement with previously persisted metric JSONs.

Selection followed the strict validation-only hierarchy before any holdout test reporting:
1. **Coverage guard:** Exclude models with substantially lower prediction coverage (`> 0.05` below best coverage).
2. **Lowest validation MAE on the common evaluation subset** (`common_mae`).
3. **Peak-hour MAE** (top 3 actual-demand hours per day).
4. **Prediction coverage**.
5. **RMSE**.
6. **Runtime and implementation complexity**.

Test-set forecasts were evaluated **only after** freezing `artifacts/metrics/selection.json`.

---

## 2. Validation Comparison (`2012-11-06` to `2012-12-03`, `672` Expected Hours)

### Full-Coverage vs. Common-Subset (`n = 656`) Validation Results

| Model | Full MAE | Full RMSE | Full Peak MAE (Eval) | Common MAE (`n=656`) | Common RMSE | Common Peak MAE | Pred Cov | Eval Cov | Runtime (s) | Selected |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| `seasonal_naive` | 81.35 | 127.82 | 159.88 (`83/84`) | 81.35 | 127.82 | 161.60 | 0.979167 | 0.976190 | 0.0675 | No |
| **`lightgbm` (Config C)** | **49.72** | **78.40** | 110.21 (`84/84`) | **50.13** | **78.95** | 110.24 | **1.000000** | **0.997024** | 0.4866 | **Yes** |
| `holt_winters` (Config A) | 62.49 | 101.61 | **104.00** (`84/84`) | 62.78 | 102.33 | **104.53** | **1.000000** | **0.997024** | 214.4075 | No |

### Why Full-Coverage and Common-Subset Metrics Differ
- `16` timestamps out of `672` are excluded from the common validation subset (`656` hours remain):
  - `14` hours lack `seasonal_naive` predictions (`2012-11-06 00:00..12:00` due to the Hurricane Sandy outage 168h earlier on `2012-10-30`, plus `2012-11-15 03:00` from missing `2012-11-08 03:00`).
  - `2` hours lack observed actual demand (`2012-11-08 03:00` and `2012-11-29 03:00`).
- Because `2012-11-06 00:00..12:00` immediately followed post-storm recovery and was easier for `lightgbm` and `holt_winters` than average validation hours, excluding those 14 hours raises `lightgbm` MAE slightly (`49.72 -> 50.13`) and `holt_winters` MAE slightly (`62.49 -> 62.78`), while keeping `seasonal_naive` unchanged (`81.35`).
- Removing `2012-11-06 08:00` from `seasonal_naive` on the common subset also changes `seasonal_naive`'s common peak-hour MAE (`159.88 -> 161.60`) because `16:00` replaces `08:00` as the 3rd-highest evaluable peak hour on `2012-11-06`.

---

## 3. Selection Rationale & Trade-Offs

- **Selected Model:** **`lightgbm` (`Config C`)** (`n_estimators=300`, `learning_rate=0.05`, `num_leaves=31`, `max_depth=-1`, `min_child_samples=30`, `random_state=42`, `n_jobs=1`).
- **Primary Criteria Met:** Lowest validation common-subset MAE (**`50.13`** vs `62.78` for `holt_winters` and `81.35` for `seasonal_naive`) and lowest full-coverage MAE (**`49.72`**) and RMSE (**`78.40`**), while tying for highest prediction coverage (**`1.0000`**).
- **Peak-Hour Trade-Off:** On validation, `holt_winters` achieved slightly lower peak-hour MAE (`104.00` vs `110.21`), a `6.21` MAE difference on the top-3 daily hours. However, `lightgbm` outperformed `holt_winters` overall by **20.16%** on common MAE (`20.43%` full MAE), **22.84%** on common RMSE, and ran **>440x faster** (`0.49s` vs `214.41s`).
- **Coverage & Runtime Trade-Off:** `seasonal_naive` is nearly instantaneous (`0.07s`) but suffers from single-lag fragility during telemetry outages (`97.92%` validation coverage) and cannot adapt to holidays or calendar transitions. `holt_winters` achieves `100%` coverage via Kalman filtering but requires ~3.5–4.2 minutes per 28-day rolling pass on CPU due to its 170-state covariance updates. `lightgbm` delivers `100%` prediction coverage via native `NaN` handling in `<0.5s` training + `<0.02s` inference.

---

## 4. Final Holdout Test Results (`2012-12-04` to `2012-12-31`, `672` Expected Hours)

> [!IMPORTANT]
> **Final Holdout Test Metrics** — evaluated strictly **after** freezing `selection.json` (used for reporting only; did not influence selection or hyperparameters):

| Model | Full MAE | Full RMSE | Full Peak MAE (Eval) | Common MAE (`n=668`) | Common RMSE | Common Peak MAE | Pred Cov | Eval Cov | Runtime (s) | Selected |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| `seasonal_naive` | 63.06 | 110.35 | 116.94 (`84/84`) | 63.06 | 110.35 | 116.94 | 0.997024 | 0.994048 | 0.0737 | No |
| **`lightgbm` (Config C)** | **40.73** | **65.29** | **80.53** (`84/84`) | **40.84** | **65.39** | **80.53** | **1.000000** | **0.997024** | 0.0145 *(predict)* | **Yes** |
| `holt_winters` (Config A) | 59.27 | 102.18 | 90.74 (`84/84`) | 59.41 | 102.33 | 90.74 | 1.000000 | 0.997024 | 249.8064 | No |

*(Common test subset `n = 668` excludes `2` missing `seasonal_naive` predictions on `2012-12-06 03:00` and `2012-12-31 04:00`, plus `2` missing actuals on `2012-12-24 04:00` and `2012-12-25 03:00`.)*

---

## 5. Percentage Improvements & Additional Analysis

- **MAE improvement of `lightgbm` over `seasonal_naive`:**
  - Validation: **38.88%** full-coverage (`81.35 -> 49.72`), **38.38%** common-subset (`81.35 -> 50.13`)
  - Final Holdout Test: **35.40%** full-coverage (`63.06 -> 40.73`), **35.23%** common-subset (`63.06 -> 40.84`)
- **Peak-hour improvement over `seasonal_naive`:**
  - Validation: **31.07%** full-coverage (`159.88 -> 110.21`)
  - Final Holdout Test: **31.14%** full-coverage (`116.94 -> 80.53`), outperforming both `seasonal_naive` (`116.94`) and `holt_winters` (`90.74`).
- **Model Limitations:**
  - Unconstrained regression predictions produced `6` small negative values on validation (min `-3.86`) and `11` on test (min `-8.70`) during ultra-low-demand overnight hours (retained unclipped to preserve exact TreeSHAP `pred_contrib` additivity).
  - No forecast-time weather inputs are used (observed weather excluded to prevent future leakage), which limits accuracy during sudden weather disruptions.
  - Because `lightgbm` is trained on `2011-01-02..2012-11-05` without refitting on November–December, sustained multi-month demand growth beyond historical range could require periodic offline retraining in production.
- **Dashboard Suitability:** **Yes.** `lightgbm` (`Config C`) achieves `100%` prediction coverage, `0.0145s` 28-day inference latency without runtime training, deterministic artifact reproducibility (`sha256`-verified portable `.joblib` payload), and native `pred_contrib=True` compatibility for Task 8 explainability.
