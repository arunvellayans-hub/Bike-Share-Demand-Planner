# Bike-Share Demand Planner

## 1. Project Overview
An offline, leakage-safe hourly bike-share demand forecasting and operational planning prototype. It predicts system-wide bike rentals **24 hours ahead** from daily midnight (`00:00`) origins using the UCI Bike Sharing hourly dataset, pairing validated forecasts with model-specific plain-language explanations inside a three-page Streamlit application.

## 2. Problem Statement
Bike-share operators experience sharp morning and evening commute peaks alongside weekday/weekend, holiday, and seasonal shifts. Without reliable day-ahead hourly forecasts, operations teams lack clear visibility into total daily demand and peak-hour timing for staffing and rebalancing preparation.

## 3. Objective and Scope
- **Granularity & Target:** System-wide total hourly bike rentals (`cnt`).
- **Horizon & Origin:** Rolling 24-hour forecasts (`00:00`–`23:00`) issued from daily `00:00` origins.
- **Evaluation Period:** Chronological 28-day validation (`2012-11-06`–`2012-12-03`) and 28-day holdout test (`2012-12-04`–`2012-12-31`).
- **Out of Scope:** Station-level demand forecasting, live streaming data ingestion, real-time fleet monitoring, and automated bike redistribution/routing optimization. This is a historical planning simulation prototype.

## 4. Key Features
- **Strict Leakage Prevention:** Causal `timestamp < 00:00` feature cutoffs; post-hoc (`casual`, `registered`) and observed-only weather columns excluded.
- **Honest Missing-Data Handling:** `165` missing timestamps preserved as `NaN` (never zero-filled or interpolated); coverage reported separately from accuracy.
- **Raw vs. Display Separation:** Negative raw predictions preserved for metric evaluation and TreeSHAP reconciliation, while display totals/peaks floor to `max(0, raw)` with explicit clipping flags.
- **Model-Specific Explainability:** Native TreeSHAP for LightGBM, 7-day-lag reference for Seasonal Naive, and additive state-space decomposition for Holt-Winters.
- **Offline Streamlit Dashboard:** Three operational views (**Daily Planning**, **Model Performance**, **Trust & Methodology**) consuming frozen artifacts without runtime model training.

## 5. Dataset
- **Source:** UCI Bike Sharing hourly dataset (`data/raw/hour.csv`), available from the [UCI Machine Learning Repository (Bike Sharing Dataset)](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset).
- **Placement:** `data/raw/hour.csv` is included in this repository; if reproducing from a fresh download, extract `hour.csv` from the UCI dataset ZIP archive into `data/raw/hour.csv`.
- **Date Range:** `2011-01-01 00:00:00` to `2012-12-31 23:00:00`.
- **Calendar Grid:** `17,544` expected hourly timestamps (`17,379` observed; `165` missing, including Hurricane Sandy gaps).

## 6. Implemented Architecture
1. `src/data/` — Ingestion, schema validation, calendar reindexing (`keep_nan`), and chronological train/validation/test splitting.
2. `src/features/` — Leakage-safe calendar, lag (`24h`, `48h`, `168h`), and rolling (`7d`, `28d` same-hour) feature generation.
3. `src/models/` — Seasonal Naive (`168h`), LightGBM (`Config A/B/C`), and Holt-Winters (`Config A/B/C`) forecasters.
4. `src/evaluation/` — Coverage-aware MAE, RMSE, peak-hour MAE, common-subset alignment, and validation-only model selection.
5. `src/explainability/` — Model-faithful adapters, comparable-day benchmarking, rule-based reliability checks, and plain-language templates.
6. `src/utils/` — Non-negative display transformation (`apply_non_negative_display_layer`).
7. `app/` — Three-page offline Streamlit + Plotly application (`Daily Planning`, `Model Performance`, `Trust & Methodology`).

## 7. Forecasting Approaches
- **Seasonal Naive (`period = 168h`):** Repeats observed rentals from the exact same hour 7 days earlier (`Unavailable` when lagged observation is missing).
- **LightGBM (`Config C`, Selected):** Gradient-boosted trees trained on `16,015` non-missing training rows using `14` legitimate forecast-time features (`8` calendar + `6` causal demand lags/rolling stats).
- **Holt-Winters (`Config A`):** Additive state-space exponential smoothing (`seasonal_periods = 168`) refit on a rolling `42`-day (`1,008`-hour) window with a `NaN`-preserving Kalman filter.

## 8. Leakage Prevention
- Features strictly use `timestamp < forecast_origin (00:00)`.
- `casual` and `registered` are excluded (they sum to `cnt`).
- Weather variables (`temp`, `atemp`, `hum`, `windspeed`, `weathersit`) are excluded because future hourly weather forecasts are not legitimately available at the `00:00` origin.

## 9. Evaluation Methodology
- **Chronological Splits:** Train (`2011-01-01`–`2012-11-05`), Validation (`2012-11-06`–`2012-12-03`, `672` targets), Holdout Test (`2012-12-04`–`2012-12-31`, `672` targets).
- **Metrics:** MAE, RMSE, Peak-Hour MAE (`08:00`, `17:00`, `18:00`), Prediction Coverage, Evaluation Coverage, and Runtime.
- **Common Subset vs. Full Coverage:** Evaluates both per-model available hours and aligned common-subset hours (`n = 656` validation; `n = 668` test) so Seasonal Naive missing-lag days do not distort comparisons.

## 10. Model Comparison

### Validation (`2012-11-06` to `2012-12-03`)
| Model | Full MAE | Full RMSE | Full Peak MAE | Common (`n=656`) MAE | Pred Coverage | Runtime (s) |
|---|---:|---:|---:|---:|---:|---:|
| Seasonal Naive | 81.35 | 127.82 | 159.88 | 81.35 | 97.92% | 0.07 |
| **LightGBM (Config C)** | **49.72** | **78.40** | **110.21** | **50.13** | **100.00%** | **0.49** |
| Holt-Winters (Config A) | 62.49 | 101.61 | 104.00 | 62.78 | 100.00% | 214.41 |

### Holdout Test (`2012-12-04` to `2012-12-31`)
| Model | Full MAE | Full RMSE | Full Peak MAE | Common (`n=668`) MAE | Pred Coverage | Runtime (s) |
|---|---:|---:|---:|---:|---:|---:|
| Seasonal Naive | 63.06 | 110.35 | 116.94 | 63.06 | 99.70% | 0.07 |
| **LightGBM (Config C)** | **40.73** | **65.29** | **80.53** | **40.84** | **100.00%** | **0.01** |
| Holt-Winters (Config A) | 59.27 | 102.18 | 90.74 | 59.41 | 100.00% | 249.81 |

*Note: LightGBM test runtime (`0.01s`) measures inference on the pre-fitted model; Holt-Winters runtime includes rolling per-origin fitting and forecasting.*

## 11. Model Selection Rationale
**LightGBM Config C** was selected strictly on validation results (`artifacts/metrics/selection.json`, frozen prior to holdout test evaluation): it passed the coverage guard (`100.0%`), achieved the lowest validation common-subset MAE (**50.13**, a **38.38%** reduction vs. Seasonal Naive and **20.16%** vs. Holt-Winters), and ran `>400x` faster than rolling Holt-Winters (`0.49s` vs. `214.41s`).

## 12. Explainability
- **LightGBM:** Native TreeSHAP (`pred_contrib=True`) reconciling to `raw_prediction` (`2.50e-12` max error across all `56` dates).
- **Seasonal Naive:** Direct `168`-hour prior-week observation attribution.
- **Holt-Winters:** Additive level, linear trend, and `168`-hour seasonal component decomposition (`5` precomputed demo dates + deterministic in-memory fallback for all `56` dates).
- All explanations compare daily totals against comparable historical days, explain the top three predicted peaks, and clearly separate mathematical attribution from real-world causality.

## 13. Application Screenshots
- **Daily Planning (Desktop):** [docs/screenshots/daily_planning_desktop.png](docs/screenshots/daily_planning_desktop.png)
- **Daily Planning (Model Explanation):** [docs/screenshots/daily_planning_explanation.png](docs/screenshots/daily_planning_explanation.png)
- **Model Performance:** [docs/screenshots/model_performance_desktop.png](docs/screenshots/model_performance_desktop.png)
- **Trust & Methodology:** [docs/screenshots/trust_methodology_desktop.png](docs/screenshots/trust_methodology_desktop.png)
- **Responsive Narrow Viewport (`768x900`):** [docs/screenshots/daily_planning_narrow_768.png](docs/screenshots/daily_planning_narrow_768.png)

## 14. Installation (Windows PowerShell / Command Prompt)
```powershell
git clone https://github.com/arunvellayans-hub/Bike-Share-Demand-Planner.git
cd Bike-Share-Demand-Planner
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 15. Running the Application
```powershell
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```
The dashboard loads frozen forecasts, metrics, and explanations from `artifacts/` and `data/processed/` completely offline.

## 16. Running Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## 17. Demo Video & Repository Metadata
- **Demo Video Walkthrough:** `[Demo Video Link Pending Recording]` — see the 3–5 minute recording script in [docs/DEMO_VIDEO_SCRIPT.md](docs/DEMO_VIDEO_SCRIPT.md).
- **Recommended GitHub Description:** *Offline, leakage-safe 24-hour bike-share demand forecasting & explainable planning dashboard (LightGBM, Holt-Winters, Seasonal Naive, Streamlit).*
- **Recommended GitHub Topics:** `time-series-forecasting`, `bike-sharing`, `lightgbm`, `holt-winters`, `explainable-ai`, `treeshap`, `streamlit`

## 18. Repository Structure
```text
Bike-Share-Demand-Planner/
├── .streamlit/config.toml        # Light theme configuration
├── app/                          # 3-page Streamlit application
│   ├── streamlit_app.py          # Entrypoint & sidebar routing
│   ├── data_loader.py            # Read-only artifact & on-demand HW loader
│   ├── theme.py                  # Design tokens & responsive CSS
│   ├── components/               # Navigation, header, summary, chart, peaks, explanations, reliability
│   └── views/                    # daily_planning.py, model_performance.py, trust_methodology.py
├── artifacts/                    # Frozen models, forecasts, metrics & explanations
├── configs/config.yaml           # Pipeline configuration
├── data/                         # raw/ (UCI dataset) & processed/ (splits & features)
├── docs/                         # Project summary (MD/PDF), methodology, experiments & audits
├── src/                          # Data, features, models, evaluation, explainability & display utils
├── tests/                        # Automated pytest suite
├── .gitignore
├── README.md
└── requirements.txt
```

## 19. Reproducibility
- All `15` frozen backend artifacts (`lightgbm_model.joblib`, `lightgbm_config.json`, `selection.json`, `6` forecast Parquets, `6` metric JSONs) have verified SHA-256 checksums recorded in [docs/PACKAGING_VERIFICATION.md](docs/PACKAGING_VERIFICATION.md).
- Detailed experiment records, trustworthiness analysis, and requirement traceability are available in [docs/MODEL_EXPERIMENTS_AND_SELECTION.md](docs/MODEL_EXPERIMENTS_AND_SELECTION.md), [docs/TRUSTWORTHINESS_AND_METHODOLOGY.md](docs/TRUSTWORTHINESS_AND_METHODOLOGY.md), [docs/PROJECT_SUMMARY.pdf](docs/PROJECT_SUMMARY.pdf), and [docs/ASSIGNMENT_REQUIREMENT_AUDIT.md](docs/ASSIGNMENT_REQUIREMENT_AUDIT.md).

## 20. Limitations
- Historical simulation ending `2012-12-31`; no live forecasting or streaming updates.
- Excludes future weather forecasts.
- System-wide hourly demand only; no station-level forecasting or fleet redistribution optimization.
- Reliability badges are rule-based diagnostics, not calibrated prediction intervals.
