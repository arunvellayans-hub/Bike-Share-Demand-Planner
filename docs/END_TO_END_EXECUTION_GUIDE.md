# End-to-End Execution Guide — Bike-Share Demand Planner

Related guides: [Local Setup](LOCAL_SETUP.md) | [Project Architecture](PROJECT_ARCHITECTURE.md) | [Artifacts & Outputs Guide](ARTIFACTS_AND_OUTPUTS_GUIDE.md)

> **Important:** All 15 frozen artifacts (`lightgbm_model.joblib`, `lightgbm_config.json`, `selection.json`, 6 forecast Parquets, and 6 model/split metric JSONs) are already bundled in `artifacts/`. Run the full reproduction commands below only if you intentionally want to re-execute the pipeline from scratch.

---

## 1. Environment Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## 2. Stage-by-Stage Pipeline Execution

| Stage | Command | Source Files | Inputs | Processing | Outputs | Verification |
|---|---|---|---|---|---|---|
| **1–3. Ingestion, Validation & Split** | `.\.venv\Scripts\python.exe -m src.data.split_data` | `load_data.py`, `validate_data.py`, `split_data.py` | `configs/config.yaml`, `data/raw/bike+sharing+dataset.zip` | Reads `hour.csv`, builds `timestamp`, checks gaps/duplicates, splits `train`/`val (28d)`/`test (28d)` | `data/processed/{train,validation,test}.parquet`, `artifacts/data_audit_report.md` | Train `16,039`, Val `670`, Test `670` rows |
| **4. Feature Engineering & Leakage Audit** | `.\.venv\Scripts\python.exe -m src.features.feature_pipeline` | `calendar_features.py`, `lag_features.py`, `feature_pipeline.py` | `data/processed/{train,validation,test}.parquet` | Builds 14 predictors per 24h midnight origin strictly `< origin`, attaches labels, runs `validate_feature_leakage()` | `data/processed/{sample,train,validation,test}_features.parquet` | `0` leakage violations; `16,176` train, `672` val, `672` test rows |
| **5. Seasonal Naive Baseline** | `.\.venv\Scripts\python.exe -m src.models.seasonal_naive` | `seasonal_naive.py`, `metrics.py` | `data/processed/*.parquet` | Copies `cnt(t - 168h)` strictly `< origin`, preserves missing lags as `NaN` | `artifacts/forecasts/seasonal_naive_*.parquet`, `artifacts/metrics/seasonal_naive_*.json` | Val MAE `81.35` (`97.92%` cov); Test MAE `63.06` (`99.70%` cov) |
| **6–7. LightGBM Tuning & Eval** | `.\.venv\Scripts\python.exe -m src.models.lightgbm_model` | `lightgbm_model.py`, `metrics.py` | `data/processed/*_features.parquet` | Tunes `Config A/B/C` on validation, saves `Config C`, evaluates val & test | `lightgbm_model.joblib`, `lightgbm_config.json`, `lightgbm_*.parquet`, `lightgbm_tuning.csv` | Val MAE `49.72`, Test MAE `40.73` (`100%` cov) |
| **8. Holt-Winters Tuning & Eval** | `.\.venv\Scripts\python.exe -m src.models.holt_winters` | `holt_winters.py`, `metrics.py` | `data/processed/*.parquet` | Tunes `Config A/B/C` (`168h` state-space, `nanmean` init) on validation, evaluates val & test (~7–8m CPU) | `holt_winters_*.parquet`, `holt_winters_*.json`, `holt_winters_tuning.csv` | Val MAE `62.49`, Test MAE `59.27` (`100%` cov) |
| **9. Model Selection & Holdout Report** | `.\.venv\Scripts\python.exe -m src.evaluation.model_selection` | `model_selection.py` | All 6 forecast Parquets & metric JSONs | Recalculates full & common-subset metrics, freezes `selection.json` before test reporting | `selection.json`, `model_selection_report.json`, `final_*_comparison.csv`, `common_subset_comparison.csv` | `selected_model: "lightgbm"`, `common_mae: 50.13` val / `40.84` test |
| **10. Batch Explanation Generation** | `.\.venv\Scripts\python.exe -m src.explainability.explanation_engine` | `src/explainability/*.py`, `src/utils/display.py` | Processed Parquets, `lightgbm_model.joblib`, `holt_winters_validation.json` | Generates `56` LGB, `56` SN, `5` HW JSON explanations with raw/display separation | `artifacts/explanations/{lightgbm,seasonal_naive,holt_winters}/*.json` | `56` LGB + `56` SN + `5` HW files (`0` recon errors) |

---

## 3. On-Demand Explanation for Any Selected Date & Model

To generate an explanation in memory for any date (`2012-11-06` to `2012-12-31`), including the `51` Holt-Winters dates not pre-generated in batch:

```powershell
.\.venv\Scripts\python.exe -c "import json, pandas as pd; from pathlib import Path; from src.explainability.explanation_engine import ExplanationEngine; from src.explainability.model_adapters import HoltWintersExplanationAdapter; full_hist = pd.concat([pd.read_parquet(f'data/processed/{s}.parquet') for s in ('train','validation','test')], ignore_index=True); hw_info = json.loads(Path('artifacts/metrics/holt_winters_validation.json').read_text())['model_info']; lp = hw_info['learned_parameters']; adapter = HoltWintersExplanationAdapter(trend=True, damped_trend=False, seasonal_periods=168, history_window_days=42, learned_params=[lp['smoothing_level'], lp['smoothing_trend'], lp['smoothing_seasonal']]); exp = ExplanationEngine(full_hist).explain_forecast_day('holt_winters', adapter, '2012-12-04'); print(exp['daily_explanation']['operator_summary'])"
```

---

## 4. Test Suite & Artifact Verification

```powershell
# Run full automated test suite (55 unit, leakage, persistence, and trust-audit tests)
.\.venv\Scripts\python.exe -m pytest -v
```

Expected: `55 passed, 0 failed, 0 xfailed, 0 skipped` (~`137s`, with `24` upstream `statsmodels`/`numpy` `DeprecationWarning` messages).
