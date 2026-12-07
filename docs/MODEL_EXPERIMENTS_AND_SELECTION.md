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
| Config | `n_estimators` | `learning_rate` | `num_leaves` | `min_child_samples` | Val MAE | Val RMSE | Peak-Hour MAE | Runtime (s) | Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Config A | 200 | 0.05 | 15 | 20 | 53.99 | 83.70 | 117.67 | 0.24 | Rejected |
| Config B | 400 | 0.03 | 15 | 30 | 52.63 | 81.82 | 114.00 | 0.45 | Rejected |
| **Config C** | **300** | **0.05** | **31** | **30** | **49.72** | **78.40** | **110.21** | **0.49** | **Selected** |

### 3.2 Holt-Winters Configurations (`artifacts/metrics/holt_winters_tuning.csv`)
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

## 5. Runtime Measurement Definitions
- **LightGBM**: `lightgbm_validation.json` reports `0.4866s` (fit `0.4638s` + validation inference); `lightgbm_test.json` reports `0.0145s` (inference-only on the pre-fitted model).
- **Holt-Winters**: Rolling state-space refitting at each origin means `runtime_seconds` includes both fitting and forecasting (`213.17s` fit + `1.24s` forecast = `214.41s` on validation; `248.60s` + `1.21s` = `249.81s` on test).
- **Seasonal Naive**: Lag lookup over the 28 origins (`0.07s` validation; `0.07s` test).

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

## 8. Limitations
- Metrics evaluate point forecasts without weather forecast inputs.
- Unconstrained regression (`LightGBM`) and additive state-space (`Holt-Winters`) occasionally produce slightly negative raw predictions at ultra-low overnight hours; raw values are preserved for metric evaluation and TreeSHAP reconciliation, while a separate display layer floors negative values to `0`.
- December test errors are lower than November validation errors partly because November validation contains post-Hurricane Sandy recovery anomalies (`2012-11-06`).
