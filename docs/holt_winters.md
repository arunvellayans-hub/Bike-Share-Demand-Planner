# State-Space Holt-Winters Forecasting Documentation

## 1. Mathematical Approach & Selected Implementation

The Holt-Winters model (`src/models/holt_winters.py`) uses **Statsmodels' linear Gaussian state-space Exponential Smoothing** (`statsmodels.tsa.statespace.exponential_smoothing.ExponentialSmoothing`, `statsmodels==0.14.5`) with weekly seasonality `seasonal_periods = 168` hours (`7 days × 24 hours`).

In additive state-space form (Hyndman et al., 2008), hourly demand $y_t$ is decomposed into level $\ell_t$, optional trend $b_t$ (with optional damping $\phi \in [0.8, 0.98]$), and 168-hour seasonal component $s_t$:

$$y_t = \ell_{t-1} + \phi b_{t-1} + s_{t-m} + \varepsilon_t$$

- **Why additive seasonality:** Multiplicative seasonality is undefined or unstable near zero overnight bike counts and is unsupported in linear Gaussian state-space form; additive seasonality aligns with the observed constant-periodicity diurnal structure and avoids multiplicative blow-up.
- **Parameter conventions vs. `tsa.holtwinters.ExponentialSmoothing`:** State-space `ExponentialSmoothing` takes `trend: bool` (`True` = additive, `False` = none), `damped_trend: bool`, and `seasonal: int` (`168`, always additive) instead of `trend="add"/None` and `seasonal="add"`.

## 2. Dependency & Environment Compatibility

- **Environment:** Python `3.14.5` in `.venv` on Windows 11.
- **Statsmodels version:** `statsmodels==0.14.5` (pinned in `requirements.txt`). Versions `0.14.6` and `0.15.0` were tested and rejected because Windows Application Control blocked their `_kalman_filter` / `_tools` `.pyd` binaries.

## 3. Missing-Data Handling (Kalman Filter, Zero-Imputation-Free)

- Classic `statsmodels.tsa.holtwinters.ExponentialSmoothing` and `ETSModel` either propagate `NaN`s into all-`NaN` forecasts or require `missing="drop"`, which deletes timestamps and breaks the 168-hour seasonal phase.
- State-space `ExponentialSmoothing` runs a **Kalman filter** over a continuous hourly `DatetimeIndex(freq="h")` (`_prepare_regular_hourly_series`), natively skipping observation updates at `NaN` timestamps while advancing the transition equations ($\ell_t, b_t, s_t$) without zero-filling, dropping rows, or interpolating demand.
- **Initialization fix:** Statsmodels' built-in `"heuristic"` and `"simple"` initializers fail (`Mean of empty slice` / `NaN` forecasts) when `NaN`s fall in early cycles (such as `2011-01-02 05:00` or Hurricane Sandy on Oct 29–30, 2012). Therefore, `compute_nan_safe_initial_states()` initializes `initial_level`, `initial_trend`, and zero-centered `initial_seasonal` strictly from non-missing observations (`np.nanmean`) in `[L0, L1, ..., L_{167}]` reversed state-vector order (`initialization_method="known"`).

## 4. Minimum-History Requirement

- **`min_history_hours = 336`** (at least 2 full 168-hour weekly cycles).
- **`min_non_missing_observations = 168`** (at least 1 full week of valid observations).
- If either threshold is not met prior to a forecast origin, `fit()` sets `fit_succeeded_ = False` with an explicit `failure_reason_`, and `predict()` returns 24 rows with `prediction = NaN` and `prediction_available = False`.

## 5. Forecast-Origin Rolling Evaluation Procedure

For each daily midnight origin $D\text{ 00:00:00}$:
1. History is strictly sliced to `timestamp < D 00:00:00` (bounded to the trailing `history_window_days = 42` days / `1,008` hours = 6 weekly cycles so Kalman state covariance updates remain tractable on CPU).
2. Smoothing parameters $(\alpha, \beta, \gamma, \phi)$ are estimated by MLE **strictly on the training split** (`<= 2012-11-05 23:00`).
3. At each validation/test origin, states $(\ell, b, s)$ are filtered forward through `D - 1 day 23:00` using those frozen parameters, then forecasted 24 steps ahead (`D 00:00..23:00`). Actuals are joined afterward for evaluation only.

## 6. Validation Tuning Results (`2012-11-06` to `2012-12-03`, 672 Forecast Hours)

| Config | Trend | Damped | Seasonal | Period | Val MAE | Val RMSE | Peak MAE | Fit (s) | Forecast (s) | Failures | Selected |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Config A** | **add** | **False** | **add** | **168** | **62.49** | **101.61** | **104.00** | **213.17** | **1.24** | **0** | **Yes** |
| Config B | add | True | add | 168 | 62.80 | 102.04 | 104.59 | 271.99 | 1.21 | 0 | No |
| Config C | none | False | add | 168 | 62.78 | 102.02 | 104.56 | 153.89 | 1.22 | 0 | No |

- **Selected Configuration:** **Config A** (`trend=True, damped_trend=False, seasonal="add", seasonal_periods=168`), learned parameters: `smoothing_level=0.886515`, `smoothing_trend=0.000101`, `smoothing_seasonal=0.000102`.

## 7. Limitations

- **Computational cost of 168-state Kalman filter:** A 168-hour seasonal period induces a 170-state dense covariance update per hour; running rolling evaluation over 28 origins takes ~3.5–4.5 minutes per configuration on CPU, which is why smoothing hyperparameters are fit once on training data and filtered forward per origin over a 42-day rolling window rather than running 28 separate full BFGS optimizations.
- **Negative overnight predictions:** Additive state-space smoothing is unconstrained and produced `77` negative overnight predictions on validation (minimum `-77.36`) and `70` on test (minimum `-69.32`) when high `smoothing_level` (`0.8865`) met large negative overnight seasonal offsets.
- **No calendar/holiday awareness:** Pure univariate Holt-Winters treats public holidays (Thanksgiving, Christmas) identically to regular weekdays with the same day-of-week index.
