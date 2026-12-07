# Model Experiments and Selection

## 1. Experimental Objective
Evaluate three distinct forecasting model families on a chronological validation split (`2012-11-06` to `2012-12-03`, `28` midnight origins, `672` hourly targets), select a single model using validation-only criteria, and report final out-of-sample performance on the holdout test split (`2012-12-04` to `2012-12-31`, `28` origins, `672` hourly targets).

## 2. Models Compared
Comparing three distinct model families tests whether learned nonlinear interactions outperform simple weekly persistence and classical additive exponential smoothing:
1. **Seasonal Naive (`period = 168h`)**: Baseline repeating observed demand from the exact same hour 7 days (`168` hours) earlier. Missing historical observations yield `NaN` (`Unavailable`), never imputed zeros.
2. **LightGBM (`src/models/lightgbm_model.py`)**: Feature-based gradient-boosted decision tree regressor trained on `16,015` non-missing training hours (`2011-01-01` to `2012-11-05`) using `14` forecast-time-valid features (`8` future-known calendar features + `6` historical demand lags/rolling statistics strictly prior to `00:00` origin).
3. **Holt-Winters (`src/models/holt_winters.py`)**: Classical additive state-space exponential smoothing (`statsmodels.tsa.statespace.exponential_smoothing.ExponentialSmoothing`, `seasonal_periods = 168`) fit on a rolling `42`-day (`1,008`-hour) window prior to each `00:00` origin using a Kalman filter that preserves missing timestamps as `NaN`.

## 3. Validation Tuning Experiments
All tuning was performed strictly on the `28`-day validation split (`672` target hours, `670` observed actuals, `2` missing actual hours).

### 3.1 LightGBM Configurations (`artifacts/metrics/lightgbm_tuning.csv`)
> **Experimental Design Note:** These three LightGBM configurations are multi-parameter configuration comparisons (not one-factor-at-a-time ablations): `n_estimators`, `learning_rate`, `num_leaves`, and `min_child_samples` vary together across Configs A, B, and C.

| Config | `n_estimators` | `learning_rate` | `num_leaves` | `min_child_samples` | Val MAE | Val RMSE | Peak-Hour MAE | Runtime (s) | Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Config A | 200 | 0.05 | 15 | 20 | 53.99 | 83.70 | 117.67 | 0.24 | Rejected |
| Config B | 400 | 0.03 | 15 | 30 | 52.63 | 81.82 | 114.00 | 0.45 | Rejected |
| **Config C** | **300** | **0.05** | **31** | **30** | **49.72** | **78.40** | **110.21** | **0.49** | **Selected** |

### 3.2 Holt-Winters Configurations (`artifacts/metrics/holt_winters_tuning.csv`)
> **Experimental Design Note:** `Config A`, `Config B`, and `Config C` compare three discrete structural configurations (`trend` and `damped_trend` settings) with `seasonal='add'` (`168`h) and `nan-safe` initialization held fixed.

| Config | Trend | Damped Trend | Seasonal | Val MAE | Val RMSE | Peak-Hour MAE | Fit Runtime (s) | Forecast Runtime (s) | Total Runtime (s) | Decision |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **Config A** | `add` | `False` | `add (168)` | **62.49** | **101.61** | **104.00** | **213.17** | **1.24** | **214.41** | **Selected HW** |
| Config B | `add` | `True` | `add (168)` | 62.80 | 102.04 | 104.59 | 271.99 | 1.21 | 273.20 | Rejected |
| Config C | `none` | `False` | `add (168)` | 62.78 | 102.02 | 104.56 | 153.89 | 1.22 | 155.10 | Rejected |

## 4. Validation Results: Full Coverage vs. Common Subset
Because Seasonal Naive cannot predict when `t - 168h` is missing (such as post-Hurricane Sandy gaps), it has `658/672` (`97.92%`) prediction coverage and `656/672` (`97.62%`) evaluation coverage on validation, whereas LightGBM and Holt-Winters have `672/672` (`100.0%`) prediction coverage and `670/672` (`99.70%`) evaluation coverage.

### 4.1 Validation Full-Coverage Metrics (`artifacts/metrics/final_validation_comparison.csv`)
| Model | Evaluable Hours | Pred Coverage | Eval Coverage | MAE | RMSE | Peak-Hour MAE | Runtime (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Seasonal Naive | 656 | 97.92% | 97.62% | 81.35 | 127.82 | 159.88 | 0.07 |
| **LightGBM (Config C)** | **670** | **100.00%** | **99.70%** | **49.72** | **78.40** | **110.21** | **0.49** |
| Holt-Winters (Config A) | 670 | 100.00% | 99.70% | 62.49 | 101.61 | 104.00 | 214.41 |

### 4.2 Validation Common-Subset Metrics (`n = 656` aligned hours, `artifacts/metrics/common_subset_comparison.csv`)
| Model | Common MAE | Common RMSE | Common Peak-Hour MAE |
|---|---:|---:|---:|
| Seasonal Naive | 81.347561 | 127.817384 | 161.595238 |
| **LightGBM (Config C)** | **50.126250** | **78.954869** | **110.237928** |
| Holt-Winters (Config A) | 62.782476 | 102.325047 | 104.525873 |

## 5. Runtime Measurement Definitions & Reproducible Benchmark
### 5.1 Split-Level Pipeline Timings (`artifacts/metrics/*.json`)
- **LightGBM**: `lightgbm_validation.json` reports `0.4866s` (fit `0.4638s` + validation inference); `lightgbm_test.json` reports `0.0145s` (inference-only on the pre-fitted model).
- **Holt-Winters**: Rolling state-space refitting at each origin means `runtime_seconds` includes both fitting and forecasting (`213.17s` fit + `1.24s` forecast = `214.41s` on validation; `248.60s` + `1.21s` = `249.81s` on test).
- **Seasonal Naive**: Lag lookup over the 28 origins (`0.07s` validation; `0.07s` test).

### 5.2 Controlled Side-by-Side 5-Origin Benchmark (Same Origins & Hardware)
To provide an apples-to-apples wallclock comparison across all three models on identical forecast origins without writing disk artifacts:
- **Origins (`n = 5`):** `2012-11-06`, `2012-11-14`, `2012-11-22`, `2012-12-12`, `2012-12-25`
- **Hardware & Environment:** Intel64 Family 6 Model 141 Stepping 1 (`Windows-11-10.0.26300-SP0`), Python `3.14.5`, `pandas 2.3.3`, `numpy 2.5.5`, `lightgbm 4.7.0`, `statsmodels 0.14.5`.
- **Warm-up / I/O Policy:** Cold model load (`LightGBMForecaster.load`, `0.0055s`) and `SeasonalNaive.fit` (`0.0065s`) measured separately; no disk artifact writes performed during timing.

| Model | Load / Fit (s) | Feature Gen (s) | Prediction (s) | Explanation (s) | End-to-End 5 Origins (s) | Mean / Origin (s) |
|---|---:|---:|---:|---:|---:|---:|
| **LightGBM** | `0.0055` (load) | `0.1536` | `0.0108` | `0.5733` | `0.7376` (excl. load) | **0.1475** |
| **Seasonal Naive** | `0.0065` (fit) | `0.0000` | `0.0089` | `0.3104` | `0.3258` | **0.0652** |
| **Holt-Winters** | `12.4888` (fixed-params, 5 origins) / `23.6076` (1-origin MLE fit) | `0.0000` | `0.1020` | `14.6085` | `27.1994` (fixed-params) | **5.4399** |

Note: Uncached cold-start `load_explanation_day('holt_winters', '2012-12-15')` in the Streamlit data loader (which also initializes `ExplanationEngine` once via `@st.cache_resource`) measured `10.54s`, after which `@st.cache_data` serves subsequent requests for that date in `<0.01s`.

## 6. Model Selection Decision (`artifacts/metrics/selection.json`)
LightGBM Config C was selected **strictly on validation results** (`frozen_before_test_reporting: true`) using the predefined hierarchy:
1. Passed the coverage guard (`100.0%` prediction coverage, `>=` baseline).
2. Achieved the lowest validation common-subset MAE (`50.13`), reducing error by **38.38%** vs. Seasonal Naive (`81.35`) and **20.16%** vs. Holt-Winters (`62.78`).
3. Achieved the lowest validation RMSE (`78.95` common; `78.40` full).
4. Ran `>400x` faster than Holt-Winters (`0.49s` vs. `214.41s`). Although Holt-Winters achieved slightly lower validation peak-hour MAE (`104.00` full vs. `110.21`), LightGBM's overall MAE, RMSE, and runtime advantages made it the clear operational choice.

## 7. Final Holdout Test Results (`2012-12-04` to `2012-12-31`)
| Model | Full Eval Hours | Full MAE | Full RMSE | Full Peak MAE | Common (`n=668`) MAE | Common RMSE | Common Peak MAE | Runtime (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Seasonal Naive | 668 | 63.06 | 110.35 | 116.94 | 63.06 | 110.35 | 116.94 | 0.07 |
| **LightGBM (Config C)** | **670** | **40.73** | **65.29** | **80.53** | **40.84** | **65.39** | **80.53** | **0.01** |
| Holt-Winters (Config A) | 670 | 59.27 | 102.18 | 90.74 | 59.41 | 102.33 | 90.74 | 249.81 |

## 8. Retrospective Holiday & Severe-Weather Evaluation (Observed Post-Hoc Analysis)
> **Leakage Policy Disclosure:** Future weather (`weathersit`) is **never** passed into any forecasting model at the `00:00` origin. The breakdown below was computed **strictly retrospectively** by joining frozen forecast Parquets with observed `holiday` and `weathersit` columns from `data/raw/hour.csv` across evaluable hours. Sample sizes for holidays (`n = 48` validation; `n = 23` test) and severe weather (`n = 23` validation; `n = 69` test; `n = 0` for `weathersit == 4`) are small and should be interpreted with caution.

| Split | Condition Subgroup | Evaluable Hours (`n`) | LightGBM MAE / RMSE | Holt-Winters MAE / RMSE | Seasonal Naive MAE / RMSE |
|---|---|---:|---:|---:|---:|
| **Validation** | Holiday (`holiday == 1`) | 48 | **68.02** / **97.89** | 118.88 / 190.26 | 116.46 / 177.58 |
| **Validation** | Non-Holiday (`holiday == 0`) | 622 | **48.31** / **76.70** | — | — |
| **Validation** | Severe Weather (`weathersit >= 3`) | 23 | **90.88** / **133.46** | 106.06 / 135.53 | 113.96 / 151.90 |
| **Validation** | Ordinary Weather (`weathersit <= 2`) | 647 | **48.25** / **75.71** | — | — |
| **Holdout Test** | Holiday (`holiday == 1`) | 23 | **36.11** / **64.94** | 146.04 / 212.82 | 197.35 / 261.48 |
| **Holdout Test** | Non-Holiday (`holiday == 0`) | 647 | **40.90** / **65.30** | — | — |
| **Holdout Test** | Severe Weather (`weathersit >= 3`) | 69 | **90.56** / **121.06** | 145.30 / 198.36 | 133.64 / 195.17 |
| **Holdout Test** | Ordinary Weather (`weathersit <= 2`) | 601 | **35.01** / **55.40** | — | — |

Key observations:
- Because LightGBM includes `is_holiday` as a legitimate calendar feature, its holiday error stays dramatically lower than Holt-Winters and Seasonal Naive (`36.11` vs. `146.04` and `197.35` MAE on Christmas `2012-12-25`, `n = 23`).
- Because future weather is excluded at midnight, LightGBM error roughly doubles to triples during severe weather (`90.88` vs. `48.25` MAE in validation; `90.56` vs. `35.01` MAE in test), confirming why severe-weather risk is documented as an explicit operational limitation.

## 9. Limitations
- Metrics evaluate point forecasts without weather forecast inputs and strictly use **raw predictions** (not zero-floored display values).
- Unconstrained regression (`LightGBM`) and additive state-space (`Holt-Winters`) occasionally produce slightly negative raw predictions at ultra-low overnight hours; raw values are preserved for metric evaluation and TreeSHAP reconciliation, while a separate display layer floors negative values to `0`.
- December test errors are lower than November validation errors partly because November validation contains post-Hurricane Sandy recovery anomalies (`2012-11-06`).
