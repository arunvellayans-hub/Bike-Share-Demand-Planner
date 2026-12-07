# Interview and Project Walkthrough — Bike-Share Demand Planner

Related guides: [Project Architecture](PROJECT_ARCHITECTURE.md) | [Learning Guide](LEARNING_GUIDE.md) | [Model Selection Report](model_selection.md)

---

## 1. 30-Second Introduction
> "I built an offline, leakage-safe bike-share demand forecasting and decision-support backend that predicts system-wide hourly rentals 24 hours ahead from daily midnight origins. I compared Seasonal Naive, LightGBM, and 168-hour state-space Holt-Winters on a strict chronological split, selected LightGBM (`40.73` test MAE, `35.4%` better than Seasonal Naive), and built a deterministic, model-faithful explainability engine verified by 55 automated tests and independent audits."

## 2. Two-Minute Technical Overview
- **Problem:** Predict 24 hourly system-wide bike rentals (`00:00..23:00`) at midnight using UCI Bike Sharing data (`17,379` observed hours across `2011–2012`), without leaking future targets or future weather.
- **Data & Features:** Strict chronological split (`train` through `2012-11-05`, `28d` validation, `28d` test). Missing hours stay `NaN` rather than `0`. Features use 8 known-future calendar variables and 6 lag/rolling demand features strictly `< forecast_origin`, verified by an automated leakage validator.
- **Models & Selection:** Seasonal Naive (`168h` lag, `81.35` val MAE), Holt-Winters (`168h` state-space Kalman filter, `62.49` val MAE), and LightGBM (`Config C`, `49.72` val MAE, `100%` coverage). Selection was frozen in `selection.json` with SHA-256 hash verification before evaluating the holdout test split (`40.73` test MAE).
- **Explainability:** Each model has a dedicated adapter (`pred_contrib=True` TreeSHAP for LightGBM, `t - 168h` lookup for Seasonal Naive, Kalman `level + trend + seasonal` for Holt-Winters), paired with 4-tier comparable-day baselines, deterministic reliability flags, and a separated `raw_prediction` vs. non-negative `display_prediction` layer.

## 3. Five-Minute Architecture Walkthrough
Walk through the 5 stages in [`docs/PROJECT_ARCHITECTURE.md`](PROJECT_ARCHITECTURE.md):
1. **Ingestion & Audit (`src/data/`)** — ZIP reading, schema & gap checks (`data_audit_report.md`), chronological splits.
2. **Origin-Aware Features (`src/features/`)** — 24h midnight-origin horizon generation + `validate_feature_leakage()`.
3. **Three Forecasting Engines (`src/models/`)** — Same origin contract across Seasonal Naive, LightGBM, and Holt-Winters.
4. **Validation-Only Selection (`src/evaluation/`)** — Common-subset alignment (`n=656` val, `n=668` test), frozen `selection.json`, untouched test reporting.
5. **Model-Faithful Explainability (`src/explainability/`, `src/utils/display.py`)** — Algebraic reconciliation against `raw_prediction`, non-negative `display_prediction` for totals/peaks, plain-language templates with regex jargon blocking, and qualitative reliability flags.

## 4. Tailored Talking Points by Audience
- **Software Engineering Interviewer:** Emphasize modular monolith boundaries, config-driven relative paths (`configs/config.yaml`), SHA-256 artifact freezing, `tmp_path` test isolation so tests never mutate frozen artifacts, and `55` automated unit/regression/trust tests.
- **ML Interviewer:** Emphasize leakage prevention (no `casual`/`registered`/future weather, `< origin` lag lookups), common-subset evaluation (`n=656` vs `672` when SN has `NaN`s), `NaN`-preserving Kalman filtering in Holt-Winters, TreeSHAP reconciliation (`2.50e-12`), and perturbation caveats (correlated tree interactions vs. causal claims).
- **Project Evaluator:** Highlight the independent audit trail (`quality_audit_tasks_1_to_5.md`, `forecast_accuracy_audit.md`, `warning_remediation_report.md`, `task9_independent_explanation_audit.md`, `tasks_1_9_final_acceptance_report.md`) and how `W1` (clipped-summary wording) and HW 6-decimal rounding were caught and fixed without altering frozen metrics.
- **Non-Technical Stakeholder:** Focus on daily ridership briefings (`"4,776 rentals, 9.8% below comparable weekdays"`), top-3 peak hours for crew scheduling (`1–2 hours ahead`), clear plain-English drivers, and honest `"Less reliable"` flags on holidays or post-outage weeks.

## 5. Key Design Decisions, Failures & Why No LLM
- **Why No LLM?** LLMs can hallucinate numbers, invent causal claims, require API keys/network access, and drift across runs. Deterministic templates grounded directly in `pred_contrib`, `t - 168h`, and Kalman states guarantee `0` invented numbers, `0` causal claims, and `100%` offline repeatability.
- **Known Limitations:** (1) No forecast-time weather inputs (by design to avoid leakage); (2) unconstrained additive LightGBM/Holt-Winters can emit small negative overnight raw values (handled via `display_prediction = max(0, raw_prediction)`); (3) Holt-Winters batch pre-generates `5/56` dates for CPU speed (`51` generated on demand).
- **Future Improvements:** Integrate genuine historical *weather forecast* archives (if available at midnight origin), add conformal prediction intervals for calibrated uncertainty, and build the Task 10 Streamlit dashboard on top of these verified artifacts.
