# Project Architecture — Bike-Share Demand Planner (Tasks 1–9)

Related guides: [File-by-File Guide](FILE_BY_FILE_GUIDE.md) | [Artifacts & Outputs Guide](ARTIFACTS_AND_OUTPUTS_GUIDE.md) | [End-to-End Execution Guide](END_TO_END_EXECUTION_GUIDE.md)

---

## 1. Overall Project Purpose & Requirements

The **Bike-Share Demand Planner** is an offline, leakage-safe forecasting and decision-support backend that predicts system-wide hourly bike rentals **24 hours ahead** from daily midnight forecast origins (`00:00:00`) using the UCI Bike Sharing hourly dataset (`data/raw/hour.csv`, `2011-01-01` to `2012-12-31`).

Core engineering constraints:
- **Strict Forecast-Origin Protocol:** Predict `00:00..23:00` of day $D$ using only historical observations strictly before `D 00:00:00` plus known calendar attributes of day $D$.
- **Zero Leakage:** Exclude `cnt`, `casual`, `registered`, and observed weather (`temp`, `atemp`, `hum`, `windspeed`, `weathersit`) as predictors.
- **Missing-Data Preservation:** Missing hourly timestamps stay `NaN` (never zero-filled).
- **Validation-Only Selection:** Hyperparameter tuning and champion selection occur strictly on the 28-day validation split (`2012-11-06`–`2012-12-03`) before evaluating the 28-day holdout test split (`2012-12-04`–`2012-12-31`).
- **Fully Offline:** Zero cloud APIs or external LLMs; all explanations are deterministic and grounded in native model outputs.

---

## 2. High-Level Architecture & Modular Monolith Design

The backend is structured as a **single-repository modular monolith** under `src/`, driven by [`configs/config.yaml`](../configs/config.yaml), with clear package boundaries:

- `src/data/` — Raw ZIP ingestion, schema/gap validation, chronological splitting (`train`, `validation`, `test`).
- `src/features/` — Origin-safe calendar, lag (`24h`, `48h`, `168h`), and rolling (`7d`, `28d`) feature generation + leakage validator.
- `src/models/` — Three forecasting implementations (`SeasonalNaiveForecaster`, `LightGBMForecaster`, `HoltWintersForecaster`).
- `src/evaluation/` — Coverage-aware metric calculation, common-subset alignment, validation-only champion selection, SHA-256 manifest freezing.
- `src/explainability/` — Model-specific adapters (`pred_contrib`, `168h` lookup, Kalman state-space decomposition), comparable-day analysis, reliability assessment, deterministic plain-language templates.
- `src/utils/` — Presentation-layer non-negative display clipping (`display_prediction = max(0, raw_prediction)`).

### Overall System Architecture

```mermaid
flowchart TD
    Raw["Raw UCI ZIP / hour.csv"] --> Data["src/data (load_data, validate_data, split_data)"]
    Data --> Proc["data/processed/*.parquet"]
    Proc --> Feat["src/features (calendar, lag, feature_pipeline)"]
    Feat --> FeatParq["data/processed/*_features.parquet"]
    Proc --> SN["src/models/seasonal_naive.py"]
    Proc --> HW["src/models/holt_winters.py"]
    FeatParq --> LGB["src/models/lightgbm_model.py"]
    SN --> Fcast["artifacts/forecasts/*.parquet"]
    HW --> Fcast
    LGB --> Fcast
    LGB --> ModelBin["artifacts/models/lightgbm_model.joblib"]
    Fcast --> Eval["src/evaluation (metrics.py, model_selection.py)"]
    Eval --> Sel["artifacts/metrics/selection.json"]
    ModelBin --> Exp["src/explainability/explanation_engine.py"]
    Proc --> Exp
    Disp["src/utils/display.py"] --> Exp
    Exp --> ExpOut["artifacts/explanations/{model}/{date}.json"]
```

---

## 3. Data Pipeline & Chronological Splitting

1. [`load_hourly_data_from_config`](../src/data/load_data.py) reads `hour.csv` directly from `data/raw/bike+sharing+dataset.zip` and builds `timestamp = dteday + hr hours`.
2. [`validate_hourly_data`](../src/data/validate_data.py) checks schema, numeric types, duplicate timestamps, missing CSV cells, and hourly gaps via [`detect_missing_hours`](../src/data/validate_data.py) without imputing missing rows.
3. [`split_chronological`](../src/data/split_data.py) partitions the timeline without shuffling into:
   - **Train:** `2011-01-01 00:00` – `2012-11-05 23:00` (`16,039` observed rows across `675` days)
   - **Validation:** `2012-11-06 00:00` – `2012-12-03 23:00` (`670` observed rows across `28` days, `672` expected hours)
   - **Test:** `2012-12-04 00:00` – `2012-12-31 23:00` (`670` observed rows across `28` days, `672` expected hours)

```mermaid
flowchart LR
    Zip["bike+sharing+dataset.zip"] --> Load["load_hourly_data_from_zip()"]
    Load --> Val["validate_hourly_data()"]
    Val --> Split["split_chronological(val=28d, test=28d)"]
    Split --> Train["train.parquet (16,039 rows)"]
    Split --> Valid["validation.parquet (670 rows)"]
    Split --> Test["test.parquet (670 rows)"]
    Val --> Audit["artifacts/data_audit_report.md"]
```

---

## 4. Feature Engineering & Leakage Safeguards

[`generate_features_for_origin`](../src/features/feature_pipeline.py) constructs `24` rows per midnight origin using exactly `14` predictors (`get_predictor_columns()`):
- **8 Calendar predictors** ([`calendar_features.py`](../src/features/calendar_features.py)): `hour`, `day_of_week`, `day_of_month`, `month`, `is_weekend`, `is_holiday`, `is_workingday`, `season`.
- **6 Historical demand predictors** ([`lag_features.py`](../src/features/lag_features.py)): `lag_24`, `lag_48`, `lag_168`, `rolling_mean_7d_same_hour` (`min_periods=3`), `rolling_mean_28d_same_hour` (`min_periods=7`), `rolling_std_7d_same_hour` (`min_periods=2`).
- **Leakage Enforcement:** `_lookup_strictly_before_origin()` drops any lookup timestamp `>= forecast_origin`, and [`validate_feature_leakage`](../src/features/feature_pipeline.py) independently recomputes features from strictly pre-origin history to catch any tampering.

---

## 5. Forecasting, Tuning, Evaluation & Model Selection

```mermaid
flowchart TD
    TrF["train_features.parquet"] --> TuneLGB["tune_lightgbm_on_validation (Configs A, B, C)"]
    VaF["validation_features.parquet"] --> TuneLGB
    TuneLGB --> LGB_C["LightGBM Config C (MAE 49.72 val)"]
    Hist["train + val + test Parquets"] --> TuneHW["tune_holt_winters_on_validation (Configs A, B, C)"]
    TuneHW --> HW_A["Holt-Winters Config A (MAE 62.49 val)"]
    Hist --> SN_P["Seasonal Naive 168h (MAE 81.35 val)"]
    LGB_C --> Sel["run_model_selection_pipeline()"]
    HW_A --> Sel
    SN_P --> Sel
    Sel --> Frozen["selection.json (lightgbm frozen) + final comparisons"]
```

1. **Seasonal Naive (`src/models/seasonal_naive.py`):** Predicts `t` from `t - 168h` strictly `< origin`. Missing lags remain `NaN` (`prediction_available=False`).
2. **LightGBM (`src/models/lightgbm_model.py`):** Trains `LGBMRegressor` on `train_features.parquet` (excluding `161` rows with missing `cnt` labels, preserving `NaN` features). `Config C` (`n_estimators=300`, `learning_rate=0.05`, `num_leaves=31`, `min_child_samples=30`, `random_state=42`) wins validation tuning and is saved to `artifacts/models/lightgbm_model.joblib`.
3. **Holt-Winters (`src/models/holt_winters.py`):** Uses `statsmodels.tsa.holtwinters.ExponentialSmoothing` / `HoltWintersResults` state-space representation (`seasonal="add"`, `seasonal_periods=168`, 42-day trailing window, `NaN`-preserving `1h` grid, `nanmean` initial states). `Config A` (`trend=True`, `damped_trend=False`) wins validation tuning.
4. **Evaluation & Selection (`src/evaluation/metrics.py`, `src/evaluation/model_selection.py`):** Recalculates MAE, RMSE, peak-hour MAE, prediction coverage, and evaluation coverage on both full splits and the `align_common_evaluation_subset` (`n=656` val, `n=668` test), freezes `artifacts/metrics/selection.json` with SHA-256 verification of `lightgbm_model.joblib`, and reports untouched holdout test metrics (`40.73` full MAE, `40.84` common MAE).

---

## 6. Explainability, Display Layer & Reliability Architecture

```mermaid
flowchart LR
    Origin["Midnight Origin + History < Origin"] --> Comp["comparable_days.py (4-tier fallback)"]
    Origin --> Adap["model_adapters.py (LGB pred_contrib / SN 168h / HW statespace)"]
    Adap --> Raw["raw_prediction (reconciliation & eval)"]
    Adap --> Disp["display.py: display_prediction = max(0, raw)"]
    Comp --> Rel["reliability.py (deterministic flags)"]
    Raw --> Rel
    Disp --> Tpl["templates.py (peak ranking, daily prose, heuristic)"]
    Rel --> Tpl
    Tpl --> JSON["Explanation JSON"]
```

- **Raw vs. Display Separation (`src/utils/display.py`):** `raw_prediction` stays unclipped so TreeSHAP `pred_contrib` (`2.50e-12` max error) and Holt-Winters state-space components (`0.0` max error) reconcile algebraically, while `display_prediction = max(0, raw_prediction)` drives displayed daily totals, peak rankings, and operator warnings (`Unavailable` preserved for missing Seasonal Naive hours).
- **Persistence & Offline Execution:** `LightGBMForecaster.load()` restores the frozen champion from `joblib`, `SeasonalNaiveForecaster` is parameter-free, and `reconstruct_holt_winters_from_metrics_json()` restores Holt-Winters offline with full `float64` precision (`0.0` diff with new `get_model_info()`).

---

## 7. Module Dependency Map

```mermaid
flowchart TD
    cfg["configs/config.yaml"] --> data["src/data"]
    data --> feat["src/features"]
    data --> models["src/models"]
    feat --> models
    models --> eval["src/evaluation"]
    utils["src/utils/display.py"] --> exp["src/explainability"]
    feat --> exp
    models --> exp
```
