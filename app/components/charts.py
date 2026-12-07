"""Primary 24-hour Plotly demand curve component."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.theme import COLORS


def render_hourly_demand_chart(
    hourly_df: pd.DataFrame,
    explanation: dict[str, Any],
) -> None:
    """Render the interactive 24-hour demand curve with explicit gap and clipping markers."""
    st.markdown('<div class="bsd-section-title">24-Hour Demand Profile</div>', unsafe_allow_html=True)

    show_comp = st.checkbox("Overlay comparable-day hourly mean", value=True)

    fig = go.Figure()

    # 1. Comparable-day hourly mean (dotted subtle reference)
    if show_comp and hourly_df["comparable_mean"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=hourly_df["hour_label"],
                y=hourly_df["comparable_mean"],
                mode="lines",
                name="Comparable-Day Mean",
                line=dict(color="#94A3B8", width=1.4, dash="dot"),
                connectgaps=False,
                hovertemplate="<b>%{x}</b><br>Comparable Mean: %{y:.0f} rentals<extra></extra>",
            )
        )

    # 2. Actual observed rentals (dashed slate line, connectgaps=False)
    if hourly_df["actual"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=hourly_df["hour_label"],
                y=hourly_df["actual"],
                mode="lines+markers",
                name="Observed Actual",
                line=dict(color=COLORS["muted"], width=1.8, dash="dash"),
                marker=dict(size=4, color=COLORS["muted"]),
                connectgaps=False,
                hovertemplate="<b>%{x}</b><br>Actual: %{y:.0f} rentals<extra></extra>",
            )
        )

    # 3. Display prediction (solid deep teal, connectgaps=False)
    customdata = list(
        zip(
            hourly_df["raw_prediction"].map(lambda v: "Unavailable" if pd.isna(v) else f"{v:.1f}"),
            hourly_df["display_status"],
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hourly_df["hour_label"],
            y=hourly_df["display_prediction"],
            mode="lines+markers",
            name="Display Prediction",
            line=dict(color=COLORS["teal"], width=2.6),
            marker=dict(size=5, color=COLORS["teal"]),
            connectgaps=False,
            customdata=customdata,
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Display Prediction: %{y:.1f} rentals<br>"
                "Raw Prediction: %{customdata[0]}<br>"
                "Status: %{customdata[1]}<extra></extra>"
            ),
        )
    )

    # 4. Top-3 peak markers
    peaks = explanation.get("top_three_peaks", [])
    if peaks:
        peak_x = [f"{int(p['hour']):02d}:00" for p in peaks]
        peak_y = [p["predicted_rentals"] for p in peaks]
        peak_txt = [f"#{p['rank']}" for p in peaks]
        fig.add_trace(
            go.Scatter(
                x=peak_x,
                y=peak_y,
                mode="markers+text",
                name="Top 3 Predicted Peaks",
                marker=dict(
                    size=10,
                    color=COLORS["ink"],
                    symbol="diamond",
                    line=dict(width=1.5, color="#FFFFFF"),
                ),
                text=peak_txt,
                textposition="top center",
                textfont=dict(size=11, color=COLORS["ink"]),
                hovertemplate="<b>%{x}</b><br>Peak %{text}: %{y:.0f} rentals<extra></extra>",
            )
        )

    # 5. Clipped-to-zero markers (when negative raw predictions are clipped)
    clipped_rows = hourly_df.loc[hourly_df["was_clipped"] == True]  # noqa: E712
    if not clipped_rows.empty:
        fig.add_trace(
            go.Scatter(
                x=clipped_rows["hour_label"],
                y=clipped_rows["display_prediction"],
                mode="markers",
                name="Clipped to Zero (Raw < 0)",
                marker=dict(size=9, color=COLORS["amber"], symbol="triangle-up"),
                customdata=clipped_rows["raw_prediction"].map(lambda v: f"{v:.1f}").tolist(),
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Display: 0 (Clipped)<br>"
                    "Raw Model Output: %{customdata}<extra></extra>"
                ),
            )
        )

    y_candidates = [
        hourly_df["display_prediction"].max(skipna=True),
        hourly_df["actual"].max(skipna=True),
        hourly_df["comparable_mean"].max(skipna=True) if show_comp else 0.0,
    ]
    y_max = max([float(v) for v in y_candidates if pd.notna(v)] + [10.0])

    fig.update_layout(
        height=370,
        margin=dict(l=12, r=12, t=26, b=10),
        paper_bgcolor=COLORS["surface"],
        plot_bgcolor=COLORS["surface"],
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color=COLORS["ink"]),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11.5, color=COLORS["ink"]),
        ),
        xaxis=dict(
            title=None,
            showgrid=True,
            gridcolor="#F1F5F9",
            tickangle=0,
            dtick=3,
            linecolor=COLORS["border"],
            tickfont=dict(color=COLORS["muted"], size=11),
        ),
        yaxis=dict(
            title=dict(text="Rentals / Hour", font=dict(color=COLORS["ink"], size=12)),
            showgrid=True,
            gridcolor="#E2E8F0",
            zeroline=True,
            zerolinecolor=COLORS["border_strong"],
            range=[0, y_max * 1.15],
            tickfont=dict(color=COLORS["muted"], size=11),
        ),
        hovermode="x unified",
    )

    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    missing_pred_hrs = hourly_df.loc[~hourly_df["prediction_available"], "hour_label"].tolist()
    missing_act_hrs = hourly_df.loc[~hourly_df["actual_available"], "hour_label"].tolist()
    notes: list[str] = []
    if missing_pred_hrs:
        notes.append(
            f"Unavailable prediction hours (shown as gaps, never zero): {', '.join(missing_pred_hrs)}."
        )
    if missing_act_hrs:
        notes.append(
            f"Missing observed actuals (shown as gaps): {', '.join(missing_act_hrs)}."
        )
    if not clipped_rows.empty:
        clipped_hrs = ", ".join(clipped_rows["hour_label"].tolist())
        notes.append(
            f"Amber triangles indicate negative raw predictions clipped to 0 for display ({clipped_hrs})."
        )
    if notes:
        st.caption(" ".join(notes))
