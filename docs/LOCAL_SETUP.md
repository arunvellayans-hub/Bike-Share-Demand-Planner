# Local Setup Guide — Bike-Share Demand Planner Backend (v1.0)

This guide explains how to extract, configure, verify, and run the portable **Bike-Share Demand Planner** backend (`Tasks 1–9`) on **Windows 11** without any IDE, cloud API, or external LLM dependency.

---

## 1. Prerequisites

- **Operating System:** Windows 11 (verified on Windows 11 with PowerShell 5.1+).
- **Python Version:** Python **3.11+** or **3.14.5** (the reference environment runs **Python 3.14.5**).
  > **Windows Compatibility Note:** `requirements.txt` pins `pandas>=2.1,<3.0` (`2.3.3` verified) and `statsmodels==0.14.5`. Newer `pandas 3.x` / `statsmodels 0.14.6+` wheels may trigger Windows Application Control policy blocks on unsigned `.pyd` extensions under Python 3.14.

---

## 2. Extract the Delivery Archive

Extract `bike_share_demand_planner_backend_v1.0.zip` into a clean project folder (using PowerShell):

```powershell
Expand-Archive -Path .\bike_share_demand_planner_backend_v1.0.zip -DestinationPath .\Bike-Share-Demand-Planner
Set-Location .\Bike-Share-Demand-Planner
```

---

## 3. Create a Fresh Virtual Environment & Install Dependencies

```powershell
# 1. Create virtual environment
python -m venv .venv

# 2. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 3. Upgrade pip and install pinned dependencies
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

*(If PowerShell blocks script activation, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or invoke `.\.venv\Scripts\python.exe` directly without activating.)*

---

## 4. Run the Automated Test Suite

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

- **Expected result:** `55 passed` (`0 failed`, `0 xfailed`, `0 skipped`), ~`137s` runtime.
- **Expected warnings:** `24` upstream `DeprecationWarning` messages from `statsmodels/tsa/statespace/mlemodel.py:174` regarding NumPy `reshape` (harmless).

---

## 5. Dataset & Precomputed Artifacts Access

All required data and frozen/precomputed artifacts are bundled inside the archive using project-relative paths configured in [`configs/config.yaml`](../configs/config.yaml):

- **Raw UCI Dataset:** `data/raw/bike+sharing+dataset.zip`, `data/raw/hour.csv`, `data/raw/day.csv`, `data/raw/Readme.txt`
- **Processed Splits & Feature Tables:** `data/processed/{train,validation,test}.parquet` and `{train,validation,test,sample}_features.parquet`
- **Frozen Champion Model:** `artifacts/models/lightgbm_model.joblib` and `artifacts/models/lightgbm_config.json`
- **Frozen Selection Manifest:** `artifacts/metrics/selection.json` (`selected_model: "lightgbm"`, `Config C`)
- **Saved Forecasts:** `artifacts/forecasts/{seasonal_naive,lightgbm,holt_winters}_{validation,test}.parquet`
- **Saved Explanations:** `artifacts/explanations/{lightgbm,seasonal_naive}/*.json` (`56` dates each) and `artifacts/explanations/holt_winters/*.json` (`5` representative demo dates)

> **Important:** Do **not** overwrite the 15 frozen model, selection, forecast Parquet, or model/split metric JSON files unless intentionally performing a full re-run.

---

## 6. Execute Backend Pipeline Modules (Optional Reproduction)

All modules run offline via `python -m`:

```powershell
# Stage 1: Data ingestion, validation, chronological splitting (writes data/processed/*.parquet)
.\.venv\Scripts\python.exe -m src.data.split_data

# Stage 2: Origin-aware feature engineering & leakage validation
.\.venv\Scripts\python.exe -m src.features.feature_pipeline

# Stage 3: Baseline & forecasting models
.\.venv\Scripts\python.exe -m src.models.seasonal_naive
.\.venv\Scripts\python.exe -m src.models.lightgbm_model
.\.venv\Scripts\python.exe -m src.models.holt_winters   # ~7-8 min on CPU for tuning + val + test

# Stage 4: Validation-only selection & holdout comparison
.\.venv\Scripts\python.exe -m src.evaluation.model_selection

# Stage 5: Batch offline explanation generation (56 LGB, 56 SN, 5 HW demo dates)
.\.venv\Scripts\python.exe -m src.explainability.explanation_engine
```

---

## 7. Generate an On-Demand Explanation for Any Date and Model

For any of the `56` dates (`2012-11-06` through `2012-12-31`) and any model (`lightgbm`, `seasonal_naive`, `holt_winters`):

```powershell
.\.venv\Scripts\python.exe -c "import json, pandas as pd; from src.explainability.explanation_engine import ExplanationEngine; from src.explainability.model_adapters import LightGBMExplanationAdapter; from src.models.lightgbm_model import LightGBMForecaster; hist = pd.concat([pd.read_parquet('data/processed/train.parquet'), pd.read_parquet('data/processed/validation.parquet'), pd.read_parquet('data/processed/test.parquet')], ignore_index=True); engine = ExplanationEngine(hist); adapter = LightGBMExplanationAdapter(LightGBMForecaster.load('artifacts/models/lightgbm_model.joblib')); exp = engine.explain_forecast_day('lightgbm', adapter, '2012-12-12'); print(exp['daily_explanation']['operator_summary'])"
```

See [`docs/END_TO_END_EXECUTION_GUIDE.md`](END_TO_END_EXECUTION_GUIDE.md) for Holt-Winters and Seasonal Naive examples.

---

## 8. Known Limitations

- **On-demand Holt-Winters explanations:** Only `5` Holt-Winters JSONs are pre-generated in `artifacts/explanations/holt_winters/` to keep batch runtime fast; the remaining `51` dates are generated on demand via `ExplanationEngine.explain_forecast_day()`.
- **No future weather inputs:** Observed weather columns (`temp`, `atemp`, `hum`, `windspeed`, `weathersit`) are excluded to prevent forecast-time leakage.
- **Qualitative reliability flags:** Reliability labels (`"Normal reliability"` / `"Less reliable"`) are deterministic operational warnings, not calibrated prediction intervals.
