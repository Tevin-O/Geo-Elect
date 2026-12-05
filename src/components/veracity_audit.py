"""Tab 2: Forensic Veracity & Anomaly Audit."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.components.styles import render_kpi_card
from src.config import BOTTLENECK_STREAM_THRESHOLD, IEBC_STATUTORY_CAP, PALETTE


def render_veracity_tab(df_filtered: pd.DataFrame) -> None:
    """Render forensic audit of zero-variance anomalies and high-crowding centres."""
    st.subheader("Forensic Veracity & Crowding Audit")
    st.markdown(
        "Detects multi-stream registration centres exhibiting **zero intra-centre stream variance** "
        "($\\sigma_c^2 = 0.0$, exact integer-divisor allocations across streams) alongside centres exceeding "
        f"the **{BOTTLENECK_STREAM_THRESHOLD} voters/stream** bottleneck threshold."
    )

    anomalies = df_filtered[df_filtered["is_zero_var_anomaly"]]
    high_crowd = df_filtered[df_filtered["is_high_crowding"]]

    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card(
            "Zero-Variance Anomalies",
            f"{len(anomalies):,}",
            "Multi-stream centres with sigma^2 = 0.0",
            PALETTE["amber"],
        )
    with c2:
        render_kpi_card(
            "High-Crowding Centres",
            f"{len(high_crowd):,}",
            f">= {BOTTLENECK_STREAM_THRESHOLD} voters/stream",
            PALETTE["crimson"],
        )
    with c3:
        overlap = len(df_filtered[df_filtered["is_zero_var_anomaly"] & df_filtered["is_high_crowding"]])
        render_kpi_card(
            "Dual-Flagged Centres",
            f"{overlap:,}",
            "Both zero-variance & high-crowding",
            PALETTE["navy"],
        )

    st.markdown("#### Organic Stream Variance vs. Synthetic Zero-Variance Allocations")
    plot_df = df_filtered.copy()
    if len(plot_df) > 4000:
        # Preserve all anomalies and sample organic centres for responsive rendering
        organic = plot_df[~plot_df["is_zero_var_anomaly"]].sample(
            n=min(3000, int((~plot_df["is_zero_var_anomaly"]).sum())), random_state=42
        )
        plot_df = pd.concat([anomalies, organic], ignore_index=True)

    fig_scatter = px.scatter(
        plot_df,
        x="total_streams_2022",
        y="avg_voters_per_stream",
        color="Veracity_Status",
        size="centre_total_voters_2022",
        hover_name="reg_centre_name",
        hover_data=["county_name", "constituency_code", "stream_variance", "centre_total_voters_2022"],
        color_discrete_map={
            "Organic Variance": PALETTE["navy"],
            "Synthetic Anomaly (0 Var)": PALETTE["amber"],
        },
        labels={
            "total_streams_2022": "Allocated Polling Streams (2022)",
            "avg_voters_per_stream": "Average Voters per Stream",
        },
        template="plotly_white",
        height=410,
    )
    fig_scatter.add_hline(
        y=IEBC_STATUTORY_CAP,
        line_dash="dash",
        line_color=PALETTE["crimson"],
        annotation_text="IEBC Statutory Cap (700)",
    )
    fig_scatter.add_hline(
        y=BOTTLENECK_STREAM_THRESHOLD,
        line_dash="dot",
        line_color=PALETTE["amber"],
        annotation_text="Bottleneck Threshold (550)",
    )
    fig_scatter.update_layout(margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig_scatter, use_container_width=True)

    # Searchable & Filterable Audit Table
    st.markdown("#### Priority Triage & Forensic Audit Register")
    f1, f2 = st.columns([1, 2])
    with f1:
        audit_mode = st.selectbox(
            "Audit Segment",
            [
                "Zero-Variance Anomalies (sigma^2 = 0.0)",
                "High-Crowding Centres (>= 550/stream)",
                "All Filtered Centres",
            ],
        )
    with f2:
        search_q = st.text_input("Search by Centre or County Name", placeholder="e.g., Kikuyu, Kayole, Mombasa...")

    if audit_mode.startswith("Zero-Variance"):
        table_df = anomalies.copy()
    elif audit_mode.startswith("High-Crowding"):
        table_df = high_crowd.copy()
    else:
        table_df = df_filtered.copy()

    if search_q.strip():
        q = search_q.strip().lower()
        table_df = table_df[
            table_df["reg_centre_name"].str.lower().str.contains(q, na=False)
            | table_df["county_name"].str.lower().str.contains(q, na=False)
        ]

    display_cols = [
        "reg_centre_name",
        "county_name",
        "Region",
        "constituency_code",
        "reg_centre_code",
        "total_streams_2022",
        "centre_total_voters_2022",
        "avg_voters_per_stream",
        "stream_variance",
        "Veracity_Status",
        "Risk_Status",
    ]
    table_df = table_df[display_cols].sort_values(
        ["total_streams_2022", "avg_voters_per_stream"], ascending=[False, False]
    )

    st.dataframe(table_df.head(500), use_container_width=True, hide_index=True)

    csv_bytes = table_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=f"Export Filtered Audit CSV ({len(table_df):,} records)",
        data=csv_bytes,
        file_name="electoral_veracity_audit.csv",
        mime="text/csv",
    )
