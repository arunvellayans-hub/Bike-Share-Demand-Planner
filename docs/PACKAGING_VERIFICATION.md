# Packaging Verification Report — Bike-Share Demand Planner Backend (v1.0)

**Archive Name:** `bike_share_demand_planner_backend_v1.0.zip`  
**Archive Location:** `bike_share_demand_planner_backend_v1.0.zip` (project root)  
**Packaging Status:** `PASS`

---

## 1. Included & Excluded Contents

- **Included Directories:** `src/`, `tests/`, `configs/`, `artifacts/` (`forecasts/`, `explanations/`, `metrics/`, `models/`, `data_audit_report.md`), `data/` (`raw/`, `processed/`), `docs/` (including `LOCAL_SETUP.md`, `PACKAGING_VERIFICATION.md`, audit reports, and codebase architecture/learning guides).
- **Included Root Files:** `README.md`, `requirements.txt`, `.gitignore`.
- **Excluded Paths & Why:**
  - `.venv/` — Local developer virtual environment (excluded for portability; recreated via `docs/LOCAL_SETUP.md`).
  - `__pycache__/`, `*.pyc`, `*.pyo`, `.pytest_cache/`, `.coverage` — Python/pytest runtime caches and coverage artifacts.
  - `.git/`, `.vscode/`, `.idea/` — Version-control and IDE-specific metadata.
  - `bike_share_demand_planner_backend_v1.0.zip` — Self-reference excluded.

---

## 2. Clean-Extraction & Fresh-Environment Verification

- **Clean Extraction Target:** Isolated temporary directory outside the workspace (`bsdp_clean_verify`).
- **Fresh Virtual Environment:** Created fresh Python `3.14.5` `.venv` and ran `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` (`pandas==2.3.3`, `numpy==2.5.5`, `pyarrow==26.0.1`, `lightgbm==4.7.0`, `scikit-learn==1.9.1`, `statsmodels==0.14.5`, `streamlit==1.68.0`, `plotly==7.2.0`, `pyyaml==6.0.4`, `pytest==9.2.0`). *(Note: use `python -m pip` rather than `pip.exe` on Windows 11 systems with Application Control policies.)*
- **Fresh-Environment Test Execution:** `.\.venv\Scripts\python.exe -m pytest -q` → **`55 passed, 24 warnings in 150.58s`** (`0` failed, `0` xfailed, `0` skipped).

---

## 3. Frozen Artifact SHA-256 Verification (Recalculated Directly From ZIP)

All **15** frozen model, config, selection, forecast Parquet, and metric JSON artifacts were hashed directly from `bike_share_demand_planner_backend_v1.0.zip` and matched the approved Tasks 1–9 baseline verbatim:

| Frozen Artifact | Verified SHA-256 (ZIP == Baseline) |
|---|---|
| `artifacts/models/lightgbm_model.joblib` | `629940d4c305da3cefb6158de3960ad8648754c0fba87061f563cb34f594b4ab` |
| `artifacts/models/lightgbm_config.json` | `a793490fc16efa129c2686239c4d3ab1485aee168dc5eea7fe32ff62e7f0e4e6` |
| `artifacts/metrics/selection.json` | `732b5862e80fb771ef04f7fa4a12043b28de3c1c6e3cbde079e67fb6084f9a14` |
| `artifacts/forecasts/lightgbm_validation.parquet` | `057f5410c5e8a5dc2a8259863fe5857bd5e77f4273efd3635c26a2ce629bc4c3` |
| `artifacts/forecasts/lightgbm_test.parquet` | `6d826d69ee80dfc77fffa9eebef892f232c63c5d8bf3434ee201a2accfbedd5a` |
| `artifacts/forecasts/seasonal_naive_validation.parquet` | `495a29b41a2a3794634abcf59d4de50989ad8e6bbaaf9ca3cefade0cdc9503f3` |
| `artifacts/forecasts/seasonal_naive_test.parquet` | `365d157f90d86f635b15abf6b139555f9bbf4d5e780f5556d63aba1e41a314f9` |
| `artifacts/forecasts/holt_winters_validation.parquet` | `e968f8a4fe55ba8555e998c1ced11c96451404fbf160864083a61bde9e4d21fe` |
| `artifacts/forecasts/holt_winters_test.parquet` | `fa26d1a5c80647a84545757b18c176de43f0efda3b7e8d53d91c78cda2157436` |
| `artifacts/metrics/lightgbm_validation.json` | `7e242305e82f6df59a75772deb676cab7ffa7eb571fb88dbfbddee8dca4f2c5f` |
| `artifacts/metrics/lightgbm_test.json` | `7b2cd9e6323845317b7703642eda40040ca91a8b558866107378a4b62d479dd7` |
| `artifacts/metrics/seasonal_naive_validation.json` | `44e7052253a0dab88aa8a5d3943c85d8487af31c5500bf4534f1644e52c505fd` |
| `artifacts/metrics/seasonal_naive_test.json` | `96445b46563e2b0fe6901e2fa0f5a000c450ced716cb4b54400a9e4e77a53d12` |
| `artifacts/metrics/holt_winters_validation.json` | `f2d35088f7e7bda3003759e1f1f1b07d9ca8b052f75044dcdf0c90836f6e4f1d` |
| `artifacts/metrics/holt_winters_test.json` | `868efa1cdee4005296c2d1fa8be431fa89a5c759201ac41be61bd7d6d98044c2` |
