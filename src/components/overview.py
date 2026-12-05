"""Tab 1: National Overview, IEBC vs. ELOG Reconciliation, and Forensic Veracity Audit."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.analytics import compute_filtered_kpis
from src.config import (
    BOTTLENECK_STREAM_THRESHOLD,
    IEBC_STATUTORY_CAP,
    MACRO_RECONCILIATION,
    PALETTE,
)
from src.security import sanitize_search_query


def render_overview_tab(df_filtered: pd.DataFrame, df_full: pd.DataFrame) -> None:
    """Render National Overview KPIs, macro reconciliation, forensic audit, and methodology."""
    kpis = compute_filtered_kpis(df_filtered)
    is_filtered = len(df_filtered) < len(df_full)

    st.subheader("National Overview & Data Veracity Audit")
    st.markdown(
        "Auditing voter roll integrity and polling-stream capacity across Kenya's **27,187 registration centres** "
        "and **45,931 streams** ahead of the August 2027 General Election."
    )

    if is_filtered:
        st.caption(
            f"Active filter scope: **{kpis['n_centres']:,}** of **{len(df_full):,}** national registration centres."
        )

    # Top-level KPI row with citizen-friendly tooltips
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "Polling Centres",
        f"{kpis['n_centres']:,}",
        "Gazetted stations",
        help="Total IEBC registration centres in the selected region/county scope.",
    )
    c2.metric(
        "Polling Streams (2022)",
        f"{kpis['total_streams']:,}",
        "Cap: 700 voters/stream",
        help="Individual voting queues/rooms within centres. IEBC caps each stream at 700 voters.",
    )
    c3.metric(
        "Registered Voters",
        f"{kpis['total_voters_m']:.2f}M",
        f"{kpis['total_voters']:,} total",
        help="2022 baseline registered voters across the selected centres.",
    )
    c4.metric(
        "High-Risk Centres",
        f"{kpis['high_risk']:,}",
        f"{kpis['risk_pct']:.2f}% (>=550/stream)",
        delta_color="inverse",
        help="Centres averaging 550+ voters per stream, risking long election-day queues.",
    )
    c5.metric(
        "Zero-Var Anomalies",
        f"{kpis['zero_var']:,}",
        f"{kpis['zero_var_pct']:.2f}% (sigma^2 = 0.0)",
        delta_color="off",
        help="Multi-stream centres (>2 streams) where every stream has the exact same voter count.",
    )

    st.markdown("---")

    # Macro Reconciliation Baseline Section
    col_left, col_right = st.columns([1.1, 1.0])
    with col_left:
        st.markdown("#### IEBC vs. ELOG ECVR Snapshot Reconciliation (47 Counties)")
        st.markdown(
            "Comparing the **Official IEBC Press Release (23 Apr 2026)** against the **Enriched ELOG ECVR Snapshot** "
            "reveals reporting-cutoff deltas that must be anchored before allocating 2027 resources:"
        )
        recon_df = pd.DataFrame(
            [
                {
                    "Source": "Official IEBC Press Release (23 Apr 2026)",
                    "Counties": MACRO_RECONCILIATION["iebc_counties"],
                    "Enrolments": f"{MACRO_RECONCILIATION['iebc_enrolments']:,}",
                    "Transfers": f"{MACRO_RECONCILIATION['iebc_transfers']:,}",
                },
                {
                    "Source": "Enriched ELOG ECVR Snapshot",
                    "Counties": MACRO_RECONCILIATION["elog_counties"],
                    "Enrolments": f"{MACRO_RECONCILIATION['elog_enrolments']:,}",
                    "Transfers": f"{MACRO_RECONCILIATION['elog_transfers']:,}",
                },
                {
                    "Source": "Reconciliation Delta",
                    "Counties": 0,
                    "Enrolments": f"+{MACRO_RECONCILIATION['delta_enrolments']:,} (+{MACRO_RECONCILIATION['delta_enrolments_pct']}%)",
                    "Transfers": f"+{MACRO_RECONCILIATION['delta_transfers']:,} (+{MACRO_RECONCILIATION['delta_transfers_pct']}%)",
                },
            ]
        )
        st.dataframe(recon_df, width="stretch", hide_index=True)

    with col_right:
        fig_recon = go.Figure(
            data=[
                go.Bar(
                    name="IEBC Press Release (23 Apr 2026)",
                    x=["New Enrolments", "Voter Transfers"],
                    y=[MACRO_RECONCILIATION["iebc_enrolments"], MACRO_RECONCILIATION["iebc_transfers"]],
                    marker_color=PALETTE["navy"],
                ),
                go.Bar(
                    name="Enriched ELOG ECVR Snapshot",
                    x=["New Enrolments", "Voter Transfers"],
                    y=[MACRO_RECONCILIATION["elog_enrolments"], MACRO_RECONCILIATION["elog_transfers"]],
                    marker_color=PALETTE["amber"],
                ),
            ]
        )
        fig_recon.update_layout(
            barmode="group",
            title=dict(text="IEBC vs. ELOG ECVR Reconciliation Volume", x=0.01, y=0.96),
            template="plotly_white",
            height=340,
            margin=dict(l=10, r=10, t=55, b=65),
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.18,
                xanchor="center",
                x=0.5,
                font=dict(size=12),
            ),
        )
        st.plotly_chart(fig_recon, config={"displayModeBar": True, "responsive": True})

    st.markdown("---")

    # Forensic Veracity & Crowding Audit
    st.markdown("#### Forensic Stream Veracity Audit (Organic vs. Zero-Variance Allocations)")
    anomalies = df_filtered[df_filtered["is_zero_var_anomaly"]]
    high_crowd = df_filtered[df_filtered["is_high_crowding"]]

    plot_df = df_filtered.copy()
    if len(plot_df) > 4000:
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
        height=400,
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
    fig_scatter.update_layout(
        margin=dict(l=10, r=10, t=45, b=60),
        legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5),
    )
    st.plotly_chart(fig_scatter, config={"displayModeBar": True, "responsive": True})

    with st.expander("What Do These Figures Mean? (Plain-English Guide)", expanded=False):
        st.markdown(
            "- **Bottleneck Threshold (550 voters/stream):** Stations above this line are operating near the legal limit of 700 voters per stream, meaning even minor delays can cause multi-hour queues.\n"
            "- **Zero-Variance Anomalies (amber dots):** In natural voter registration, stream sizes vary slightly (e.g., 612, 619, 608). Exact `0.0` variance across 3+ streams (such as *Kikuyu Township Pri. Sch*: 19 streams x 676 voters = 12,844) indicates top-down integer division that should be verified before gazettement."
        )

    # Searchable & Filterable Audit Table
    f1, f2 = st.columns([1, 2])
    with f1:
        audit_mode = st.selectbox(
            "Filter Audit Register",
            [
                "Zero-Variance Anomalies (sigma^2 = 0.0)",
                "High-Crowding Centres (>= 550/stream)",
                "All Filtered Centres",
            ],
        )
    with f2:
        raw_search_q = st.text_input(
            "Search by Centre or County Name",
            placeholder="e.g., Kikuyu, Kayole, Mombasa...",
            max_chars=64,
            help="Enter a polling centre or county name to filter the audit table (sanitized against script injection).",
        )
        search_q = sanitize_search_query(raw_search_q)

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

    st.dataframe(table_df.head(500), width="stretch", hide_index=True)

    csv_bytes = table_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=f"Download Audit Register CSV ({len(table_df):,} records)",
        data=csv_bytes,
        file_name="electoral_veracity_audit.csv",
        mime="text/csv",
    )

    with st.expander("Methodology & Mathematical Formulations (Technical Reference)", expanded=False):
        m1, m2 = st.columns(2)
        with m1:
            st.markdown("**1. Intra-Centre Stream Variance**")
            st.latex(r"\mu_c = \frac{1}{S_c} \sum_{j=1}^{S_c} v_{c,j}, \qquad \sigma_c^2 = \frac{1}{S_c} \sum_{j=1}^{S_c} (v_{c,j} - \mu_c)^2")
            st.markdown("**2. Regional Transfer Pressure (%)**")
            st.latex(r"\text{Transfer Pressure}_i (\%) = \left(\frac{\text{Total Transfers}_i}{\text{New Enrolments}_i}\right) \times 100")
            st.markdown("**3. Kruskal-Wallis One-Way ANOVA**")
            st.latex(r"H = \frac{12}{N(N+1)} \sum_{k=1}^{g} \frac{R_k^2}{n_k} - 3(N+1)")
        with m2:
            st.markdown("**4. Feature Standardization**")
            st.latex(r"z_{i,j} = \frac{x_{i,j} - \mu_j}{\sigma_j}")
            st.markdown("**5. SHAP Additive Attribution**")
            st.latex(r"f(\mathbf{x}_c) = \phi_0 + \sum_{j=1}^{M} \phi_{c,j}")
            st.markdown("**6. LIME Local Surrogate**")
            st.latex(r"\xi(\mathbf{x}) = \arg\min_{g \in G} \mathcal{L}(f, g, \pi_{\mathbf{x}}) + \Omega(g)")
