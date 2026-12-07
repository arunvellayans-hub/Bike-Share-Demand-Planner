"""Design tokens, semantic status helpers, and restrained enterprise CSS for Streamlit."""

from __future__ import annotations

import html
import streamlit as st

COLORS = {
    "bg": "#F3F6F8",
    "surface": "#FFFFFF",
    "surface_subtle": "#F8FAFC",
    "ink": "#172B42",
    "muted": "#64748B",
    "muted_dark": "#475569",
    "border": "#E2E8F0",
    "border_strong": "#CBD5E1",
    "teal": "#168F91",
    "blue": "#4779B7",
    "green": "#27845B",
    "green_bg": "#ECFDF5",
    "amber": "#B7791F",
    "amber_bg": "#FFFBEB",
    "red": "#C45151",
    "red_bg": "#FEF2F2",
    "neutral_bg": "#F1F5F9",
}


def reliability_badge_colors(status: str) -> tuple[str, str]:
    """Return (text_color, background_color) for a reliability status string."""
    lower = (status or "").lower()
    if "normal" in lower:
        return COLORS["green"], COLORS["green_bg"]
    if "caution" in lower or "holiday" in lower or "clipped" in lower or "sparse" in lower:
        return COLORS["amber"], COLORS["amber_bg"]
    if "less" in lower or "reduced" in lower or "unavailable" in lower or "missing" in lower or "failed" in lower:
        return COLORS["red"], COLORS["red_bg"]
    return COLORS["ink"], COLORS["neutral_bg"]


def render_pill(label: str, text_color: str, bg_color: str) -> str:
    """Return an inline HTML status pill with restrained styling and safe wrapping."""
    safe_label = html.escape(label)
    return (
        f'<span style="display:inline-block;padding:2px 8px;border-radius:4px;'
        f'font-size:12px;font-weight:600;line-height:1.4;white-space:normal;max-width:100%;'
        f'color:{text_color};background:{bg_color};'
        f'border:1px solid {COLORS["border"]};">{safe_label}</span>'
    )


def inject_global_styles() -> None:
    """Inject clean, enterprise-grade light CSS without gradients, glassmorphism, or neon."""
    st.markdown(
        f"""
        <style>
        html, body, [class*="css"] {{
            font-family: "Inter", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
            color: {COLORS["ink"]};
        }}
        .stApp {{
            background-color: {COLORS["bg"]};
            color: {COLORS["ink"]};
        }}
        header[data-testid="stHeader"] {{
            background-color: {COLORS["bg"]};
            border-bottom: 1px solid {COLORS["border"]};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {COLORS["surface"]};
            border-right: 1px solid {COLORS["border"]};
            color: {COLORS["ink"]};
        }}
        section[data-testid="stSidebar"] * {{
            color: {COLORS["ink"]};
        }}
        section[data-testid="stMain"] {{
            min-width: 0;
            max-width: 100%;
            overflow-x: hidden;
        }}
        .block-container {{
            padding-top: 2.25rem;
            padding-bottom: 2.5rem;
            max-width: 1200px;
        }}
        label[data-testid="stWidgetLabel"] p,
        div[data-testid="stCheckbox"] label p,
        div[data-testid="stCaptionContainer"] p {{
            color: {COLORS["muted_dark"]} !important;
            font-size: 13px;
            font-weight: 500;
        }}
        .bsd-surface {{
            background-color: {COLORS["surface"]};
            border: 1px solid {COLORS["border"]};
            border-radius: 6px;
            padding: 16px 20px;
        }}
        .bsd-editorial-primary {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 16px 24px;
            align-items: start;
        }}
        .bsd-editorial-secondary {{
            display: flex;
            flex-wrap: wrap;
            gap: 10px 24px;
            align-items: center;
            padding-top: 12px;
            margin-top: 14px;
            border-top: 1px solid {COLORS["border"]};
            font-size: 13px;
            color: {COLORS["muted_dark"]};
        }}
        .bsd-two-col-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
            gap: 14px;
            align-items: stretch;
        }}
        .bsd-kicker {{
            font-size: 11.5px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {COLORS["muted"]};
            margin-bottom: 4px;
        }}
        .bsd-primary-val {{
            font-size: 24px;
            font-weight: 700;
            color: {COLORS["ink"]};
            font-variant-numeric: tabular-nums;
            line-height: 1.2;
        }}
        .bsd-sub {{
            font-size: 12.5px;
            color: {COLORS["muted_dark"]};
            margin-top: 4px;
            line-height: 1.45;
        }}
        .bsd-section-title {{
            font-size: 16px;
            font-weight: 600;
            color: {COLORS["ink"]};
            margin: 22px 0 8px 0;
            letter-spacing: -0.01em;
        }}
        .bsd-divider {{
            border-top: 1px solid {COLORS["border"]};
            margin: 14px 0;
        }}
        .bsd-peak-row {{
            display: grid;
            grid-template-columns: 76px 120px minmax(0, 1fr);
            gap: 8px 16px;
            padding: 12px 0;
            border-bottom: 1px solid {COLORS["border"]};
            align-items: start;
        }}
        .bsd-peak-row:last-child {{
            border-bottom: none;
            padding-bottom: 2px;
        }}
        .bsd-peak-row:first-child {{
            padding-top: 2px;
        }}
        @media (max-width: 640px) {{
            .bsd-peak-row {{
                grid-template-columns: 1fr;
                gap: 4px;
            }}
        }}
        div[data-testid="stExpander"] {{
            background-color: {COLORS["surface"]};
            border: 1px solid {COLORS["border"]};
            border-radius: 6px;
        }}
        div[data-testid="stExpander"] summary p {{
            color: {COLORS["ink"]} !important;
            font-weight: 600;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
