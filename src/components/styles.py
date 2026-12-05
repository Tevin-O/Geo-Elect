"""Institutional civic-analytics CSS styling and KPI card helpers."""

from __future__ import annotations

import streamlit as st

from src.config import PALETTE


def inject_editorial_css() -> None:
    """Apply clean, spacious, light-first editorial typography and tabular-numeral styling."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {PALETTE["surface"]};
            color: {PALETTE["slate"]};
            font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
        }}
        .block-container {{
            padding: 1.25rem 2.25rem 2.75rem 2.25rem;
            max-width: 100%;
        }}
        h1, h2, h3, h4 {{
            color: {PALETTE["navy"]};
            letter-spacing: -0.015em;
        }}
        .kpi-card {{
            background: {PALETTE["white"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 8px;
            padding: 0.95rem 1.1rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
            height: 100%;
        }}
        .kpi-label {{
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {PALETTE["muted_slate"]};
            margin-bottom: 0.25rem;
        }}
        .kpi-value {{
            font-size: 1.55rem;
            font-weight: 700;
            font-variant-numeric: tabular-nums;
            color: {PALETTE["navy"]};
            line-height: 1.2;
            margin-bottom: 0.2rem;
        }}
        .kpi-sub {{
            font-size: 0.78rem;
            color: {PALETTE["muted_slate"]};
            font-variant-numeric: tabular-nums;
        }}
        .header-banner {{
            background: {PALETTE["white"]};
            border: 1px solid {PALETTE["border"]};
            border-left: 5px solid {PALETTE["navy"]};
            border-radius: 8px;
            padding: 1.1rem 1.4rem;
            margin-bottom: 1rem;
        }}
        .stTabs [data-baseweb="tab-list"] {{
            gap: 0.45rem;
            flex-wrap: wrap;
        }}
        .stTabs [data-baseweb="tab"] {{
            padding: 0.55rem 0.95rem;
            border-radius: 6px 6px 0 0;
            font-weight: 600;
            font-size: 0.9rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtitle: str, accent_color: str = PALETTE["navy"]) -> None:
    """Render a structured institutional KPI card with tabular numerals."""
    st.markdown(
        f"""
        <div class="kpi-card" style="border-left: 4px solid {accent_color};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value" style="color: {accent_color};">{value}</div>
            <div class="kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
