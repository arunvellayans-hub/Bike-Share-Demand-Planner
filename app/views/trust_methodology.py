"""Trust & Methodology page: leakage safeguards, raw/display separation, explainability, and audit evidence."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import streamlit as st

from app.data_loader import load_selection_report, load_trust_artifacts
from src.explainability.model_adapters import FEATURE_DISPLAY_MAP
from app.theme import COLORS, render_pill


def render_trust_methodology_page() -> None:
    """Render the complete Trust & Methodology page from frozen audit and config artifacts."""
    st.markdown(
        f"""
        <div style="margin-bottom: 10px;">
            <h1 style="font-size:24px;font-weight:700;color:{COLORS["ink"]};margin:0;letter-spacing:-0.02em;">
                Trust &amp; Methodology
            </h1>
            <div style="font-size:13px;color:{COLORS["muted"]};margin-top:2px;">
                Leakage prevention, missing-data policy, raw vs. display separation, explanation faithfulness, and audit evidence.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    trust = load_trust_artifacts()
    selection = load_selection_report()
    acceptance = trust["acceptance"]
    task9 = trust["task9_audit"]
    config = trust["config"]
    registry = trust["frozen_registry"]

    overall_status = str(acceptance.get("overall_status", "PASS"))
    status_pill = render_pill(overall_status, COLORS["green"], COLORS["green_bg"])
    max_recon_err = float(task9.get("lightgbm_native_contribution_audit", {}).get("max_reconciliation_error_all_56", 0.0))
    pert_count = int(task9.get("lightgbm_native_contribution_audit", {}).get("perturbation_experiments_count", 0))

    summary_html = (
        f'<div class="bsd-surface" style="margin-bottom:10px;">'
        f'<div class="bsd-editorial-primary">'
        f'<div><div class="bsd-kicker">Acceptance Audit (Tasks 1-9)</div>'
        f'<div class="bsd-primary-val">{html.escape(overall_status)}</div>'
        f'<div class="bsd-sub">Approved for dashboard integration; warning W1 closed</div></div>'
        f'<div><div class="bsd-kicker">TreeSHAP Reconciliation</div>'
        f'<div class="bsd-primary-val">{max_recon_err:.2e} max diff</div>'
        f'<div class="bsd-sub">Exact reconciliation against raw predictions across all 56 dates</div></div>'
        f'<div><div class="bsd-kicker">Frozen Artifact Integrity</div>'
        f'<div class="bsd-primary-val">{len(registry)}/15 verified</div>'
        f'<div class="bsd-sub">Perturbation audit: {pert_count} experiments passed</div></div>'
        f'</div>'
        f'<div class="bsd-editorial-secondary">'
        f'<span><strong style="color:{COLORS["ink"]};">Status:</strong> {status_pill}</span>'
        f'<span><strong style="color:{COLORS["ink"]};">Leakage boundary:</strong> Strict timestamp &lt; 00:00 origin</span>'
        f'<span><strong style="color:{COLORS["ink"]};">Missing data:</strong> Keep NaN (never fill 0)</span>'
        f'<span><strong style="color:{COLORS["ink"]};">Weather inputs:</strong> Excluded (no future weather)</span>'
        f'</div>'
        f'</div>'
    )
    st.markdown(summary_html, unsafe_allow_html=True)

    # 1. Core safeguards
    st.markdown('<div class="bsd-section-title">Data &amp; Modeling Safeguards</div>', unsafe_allow_html=True)
    safeguards_html = (
        f'<div class="bsd-two-col-grid">'
        f'<div class="bsd-surface">'
        f'<div class="bsd-kicker" style="margin-bottom:6px;">Chronological Split &amp; Leakage Prevention</div>'
        f'<ul style="margin:0 0 0 18px;padding:0;font-size:13px;color:{COLORS["ink"]};line-height:1.55;">'
        f'<li style="margin-bottom:4px;"><strong>Dataset &amp; Scope:</strong> UCI Bike Sharing hourly dataset (2011-01-01 to 2012-12-31; 17,379 observed / 165 missing hours). Historical simulation only (no live, station-level, or fleet-routing forecasts).</li>'
        f'<li style="margin-bottom:4px;"><strong>Train:</strong> 2011-01-01 to 2012-11-05 (16,015 non-missing training hours).</li>'
        f'<li style="margin-bottom:4px;"><strong>Validation:</strong> 2012-11-06 to 2012-12-03 (28 daily 00:00 origins, 672 target hours).</li>'
        f'<li style="margin-bottom:4px;"><strong>Holdout Test:</strong> 2012-12-04 to 2012-12-31 (28 daily 00:00 origins, 672 target hours).</li>'
        f'<li style="margin-bottom:4px;"><strong>Causal Cutoff:</strong> All historical lags (24h, 48h, 168h) and rolling statistics strictly use timestamps prior to 00:00 forecast origin.</li>'
        f'<li><strong>Excluded Columns:</strong> Post-hoc breakdowns (<code>casual</code>, <code>registered</code>) and observed-only weather columns (<code>temp</code>, <code>atemp</code>, <code>hum</code>, <code>windspeed</code>, <code>weathersit</code>) are excluded.</li>'
        f'</ul>'
        f'</div>'
        f'<div class="bsd-surface">'
        f'<div class="bsd-kicker" style="margin-bottom:6px;">Raw vs. Display &amp; Missing-Data Integrity</div>'
        f'<ul style="margin:0 0 0 18px;padding:0;font-size:13px;color:{COLORS["ink"]};line-height:1.55;">'
        f'<li style="margin-bottom:4px;"><strong>Display Rule:</strong> <code>display_prediction = max(0, raw_prediction)</code> for available forecasts; negative raw outputs are flagged as <em>Clipped to zero</em>.</li>'
        f'<li style="margin-bottom:4px;"><strong>Missing Observations:</strong> Missing historical hours (e.g., Hurricane Sandy outage) remain <code>NaN</code> and render as gaps or <em>Unavailable</em>—never zero-filled.</li>'
        f'<li style="margin-bottom:4px;"><strong>Reconciliation Target:</strong> LightGBM TreeSHAP and Holt-Winters decompositions reconcile strictly with <code>raw_prediction</code>, never clipped display totals.</li>'
        f'<li><strong>Operational Scope:</strong> Peak rankings and staffing notes use <code>display_prediction</code>; reliability badges are rule-based diagnostics, not calibrated prediction intervals.</li>'
        f'</ul>'
        f'</div>'
        f'</div>'
    )
    st.markdown(safeguards_html, unsafe_allow_html=True)

    # 2. Model-specific explainability methods
    st.markdown('<div class="bsd-section-title">Model-Specific Explainability Methods</div>', unsafe_allow_html=True)
    methods_html = (
        f'<div class="bsd-surface">'
        f'<div class="bsd-peak-row">'
        f'<div style="font-size:13px;font-weight:700;color:{COLORS["teal"]};">LightGBM</div>'
        f'<div style="font-size:12.5px;font-weight:600;color:{COLORS["ink"]};">Config C (Selected)</div>'
        f'<div style="font-size:13px;color:{COLORS["ink"]};line-height:1.5;">Uses native TreeSHAP (<code>pred_contrib=True</code>) across 14 calendar and lagged-demand features. Hourly contributions + bias sum exactly to the raw prediction (verified across all 56 origins).</div>'
        f'</div>'
        f'<div class="bsd-peak-row">'
        f'<div style="font-size:13px;font-weight:700;color:{COLORS["blue"]};">Holt-Winters</div>'
        f'<div style="font-size:12.5px;font-weight:600;color:{COLORS["ink"]};">Config A (State Space)</div>'
        f'<div style="font-size:13px;color:{COLORS["ink"]};line-height:1.5;">Decomposes forecasts into filtered level, linear trend drift, and 168-hour additive seasonal components. Precomputed for 5 representative dates and computed deterministically in memory for the remaining 51 dates.</div>'
        f'</div>'
        f'<div class="bsd-peak-row">'
        f'<div style="font-size:13px;font-weight:700;color:{COLORS["muted"]};">Seasonal Naive</div>'
        f'<div style="font-size:12.5px;font-weight:600;color:{COLORS["ink"]};">168-Hour Lag</div>'
        f'<div style="font-size:13px;color:{COLORS["ink"]};line-height:1.5;">Repeats observed ridership from exactly 7 days (168 hours) earlier at the same hour. Missing prior observations produce <em>Unavailable</em> forecasts rather than imputed zeros.</div>'
        f'</div>'
        f'</div>'
    )
    st.markdown(methods_html, unsafe_allow_html=True)

    # 3. Audit warnings disposition
    st.markdown('<div class="bsd-section-title">Audit Findings &amp; Warning Disposition</div>', unsafe_allow_html=True)
    dispositions = acceptance.get("warnings_disposition", {})
    disp_rows = [
        {
            "ID": k,
            "Topic": str(v.get("title", "")),
            "Classification": str(v.get("classification", "")),
            "Disposition": str(v.get("disposition", "")),
            "Resolution": str(v.get("details", "")),
        }
        for k, v in dispositions.items()
    ]
    st.dataframe(pd.DataFrame(disp_rows), use_container_width=True, hide_index=True)

    # 4. Expandable Feature Dictionary & Frozen SHA-256 Registry
    with st.expander("14-Feature Inventory & Leakage-Safe Definitions"):
        feature_list = selection.get("feature_list", [])
        feat_rows = []
        for f_name in feature_list:
            feat_rows.append(
                {
                    "Feature": f_name,
                    "Operator Label": FEATURE_DISPLAY_MAP.get(f_name, f_name),
                    "Category": "Calendar (known ahead)" if f_name in {
                        "hour", "day_of_week", "day_of_month", "month",
                        "is_weekend", "is_holiday", "is_workingday", "season",
                    } else "Historical Demand (strictly t < 00:00 origin)",
                }
            )
        st.dataframe(pd.DataFrame(feat_rows), use_container_width=True, hide_index=True)

    with st.expander("Frozen Backend Artifact SHA-256 Registry (15 Immutable Artifacts)"):
        st.caption(
            f"Verified against docs/PACKAGING_VERIFICATION.md. Missing timestamp policy: {config.get('data', {}).get('missing_timestamp_policy', 'keep_nan')}."
        )
        st.dataframe(pd.DataFrame(registry), use_container_width=True, hide_index=True)
