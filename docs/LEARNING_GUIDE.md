# Engineering & ML Learning Guide — Bike-Share Demand Planner

Related guides: [Project Architecture](PROJECT_ARCHITECTURE.md) | [File-by-File Guide](FILE_BY_FILE_GUIDE.md) | [Interview Walkthrough](INTERVIEW_AND_PROJECT_WALKTHROUGH.md)

---

## 1. What Is a Time-Series Forecasting Problem?
In this project, we predict system-wide hourly bike rentals (`cnt`) for the next **24 hours** (`00:00..23:00`) every midnight. Unlike standard tabular ML where rows are independent, hourly demand is ordered in time: morning/evening rush hours repeat daily, and weekday vs. weekend patterns repeat weekly (`168` hours).

## 2. Why Chronological Splitting Matters
Random `train_test_split` would let Tuesday's `14:00` row sit in training while Tuesday's `15:00` sits in test — letting a model peek into the future. [`split_chronological`](../src/data/split_data.py) keeps strict time order:
- **Train:** `2011-01-01`–`2012-11-05` (`16,039` rows)
- **Validation:** `2012-11-06`–`2012-12-03` (`28` days)
- **Test:** `2012-12-04`–`2012-12-31` (`28` days)

## 3. Forecast Origin & Leakage Prevention
The **forecast origin** is midnight (`00:00:00`) before the target day. Everything known *before* midnight is fair game; anything *at or after* midnight (actual `cnt`, `casual`, `registered`, or observed weather `temp`/`hum`/`windspeed`) is forbidden. [`_lookup_strictly_before_origin`](../src/features/lag_features.py) enforces `timestamp < forecast_origin`, and [`validate_feature_leakage`](../src/features/feature_pipeline.py) catches tampering.

## 4. Lag and Rolling Features
- **`lag_24`, `lag_48`, `lag_168`:** Demand at the same hour yesterday, 2 days ago, and 7 days ago (`168h`).
- **`rolling_mean_7d_same_hour`, `rolling_mean_28d_same_hour`, `rolling_std_7d_same_hour`:** Short- and medium-term level and volatility at the same hour of day, using `min_periods` (`3`, `7`, `2`) so missing hours remain `NaN` instead of becoming fake zeros.

## 5. Three Complementary Models
- **Seasonal Naive (`src/models/seasonal_naive.py`):** Copies `cnt(t - 168h)`. Fast (`0.07s`) and transparent, but fails (`NaN`) when `t - 168h` is missing (e.g., `13` hours on `2012-11-06` after Hurricane Sandy) and cannot adapt to holidays.
- **Gradient Boosting / LightGBM (`src/models/lightgbm_model.py`):** Fits an ensemble of decision trees (`LGBMRegressor`) on all `14` calendar + lag/rolling features, handles `NaN` lags natively (`100%` coverage), and captures nonlinear calendar/holiday interactions (`49.72` val MAE, `40.73` test MAE).
- **Holt-Winters (`src/models/holt_winters.py`):** Univariate state-space exponential smoothing decomposing the series into `level + trend + 168h seasonal` via Kalman filtering (`62.49` val MAE, `59.27` test MAE). Slower (~4–5s/origin) and holiday-unaware, but preserves `100%` coverage over `NaN` gaps.

## 6. Metrics: MAE, RMSE, Peak-Hour MAE & Coverage
- **MAE (Mean Absolute Error):** Average absolute error in rentals/hour — intuitive for staffing capacity.
- **RMSE:** Penalizes large misses more heavily than MAE.
- **Peak-Hour MAE:** MAE restricted to the top-3 highest-actual-demand hours per day (where bike rebalancing matters most).
- **Coverage:** Separates *prediction coverage* (did the model emit a value?) from *evaluation coverage* (was an actual label observed?). Comparing models fairly requires [`align_common_evaluation_subset`](../src/evaluation/model_selection.py) (`n=656` val, `n=668` test).

## 7. Validation vs. Holdout Testing & Model Selection
Tuning (`Config A/B/C`) and champion selection happen **only on validation**, then `selection.json` is frozen with the SHA-256 hash of `lightgbm_model.joblib` *before* touching the holdout test split. This prevents overfitting selection decisions to the test set.

## 8. Prediction Contributions (`pred_contrib`) & Time-Series Components
- **TreeSHAP (`pred_contrib=True`):** Splits each LightGBM raw prediction into `bias + sum(14 feature contributions)` (`2.50e-12` max error). **Crucial caveat:** TreeSHAP attributes *model sensitivity* across correlated trees, **not** real-world causation.
- **Holt-Winters Components:** Reads exact Kalman-filtered `level_t`, `trend_t * h`, and `seasonal.L{168-h}` states (`0.0` max diff).
- **Raw vs. Display Layer (`src/utils/display.py`):** Unconstrained regression/smoothing can dip below `0` at 02:00–04:00 AM. Keeping `raw_prediction` preserves exact algebraic reconciliation, while `display_prediction = max(0, raw_prediction)` gives operators realistic non-negative totals and peak rankings.

## 9. Deterministic Explanations, Reliability Warnings & Persistence
- **No LLM:** Templates in [`templates.py`](../src/explainability/templates.py) are 100% deterministic, offline, regex-guarded against technical jargon (`validate_operator_text`), and never invent numbers.
- **Reliability Warnings (`reliability.py`):** Qualitative operational flags (`Normal reliability` vs `Less reliable`) for holidays, outages, missing lags, volatility, and clipped raw values — explicitly **not** calibrated prediction intervals (`is_calibrated_interval: false`).
- **Persistence & Testing:** `joblib` + full `float64` JSON persistence + `55` automated tests (`pytest`) + independent audits ensure reproducibility before building the UI.
