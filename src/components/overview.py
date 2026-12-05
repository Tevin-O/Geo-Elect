"""Tab 1: Executive Overview, Macro Reconciliation, and Mathematical Methodology."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.analytics import compute_filtered_kpis
from src.components.styles import render_kpi_card
from src.config import MACRO_RECONCILIATION, PALETTE


def render_overview_tab(df_filtered: pd.DataFrame, df_full: pd.DataFrame) -> None:
    """Render Executive Overview KPIs, reconciliation delta, and methodology drawer."""
    kpis = compute_filtered_kpis(df_filtered)
    is_filtered = len(df_filtered) < len(df_full)

    st.subheader("Executive Overview & Problem Context")
    st.markdown(
        "This decision-support platform audits voter roll veracity, maps inter-county transfer pressures, "
        "and predicts polling centre capacity bottlenecks (defined as **>= 550 voters per stream**, approaching "
        "the IEBC **700-voter statutory cap**) across Kenya's **27,187 registration centres** and **45,931 streams**."
    )

    if is_filtered:
        st.caption(
            f"Showing filtered scope: **{kpis['n_centres']:,}** of **{len(df_full):,}** national registration centres."
        )

    # Top-level KPI row
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Registration Centres", f"{kpis['n_centres']:,}", "Across filtered scope", PALETTE["navy"])
    with c2:
        render_kpi_card("Polling Streams (2022)", f"{kpis['total_streams']:,}", "Statutory cap: 700/stream", PALETTE["slate"])
    with c3:
        render_kpi_card("Registered Voters", f"{kpis['total_voters_m']:.2f}M", f"{kpis['total_voters']:,} total", PALETTE["teal"])
    with c4:
        render_kpi_card(
            "High-Risk Centres",
            f"{kpis['high_risk']:,}",
            f"{kpis['risk_pct']:.2f}% (>=550/stream)",
            PALETTE["crimson"],
        )
    with c5:
        render_kpi_card(
            "Zero-Var Anomalies",
            f"{kpis['zero_var']:,}",
            f"{kpis['zero_var_pct']:.2f}% (sigma^2 = 0.0)",
            PALETTE["amber"],
        )

    st.markdown("---")

    # Macro Reconciliation Baseline Section
    col_left, col_right = st.columns([1.15, 1.0])
    with col_left:
        st.markdown("#### Macro Snapshot Reconciliation (47 Counties)")
        st.markdown(
            "Comparing the **Official IEBC Press Release (23 Apr 2026)** against the **Enriched ELOG ECVR Snapshot** "
            "highlights cumulative vs. period-cutoff reporting deltas that require explicit baseline anchoring:"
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
        st.dataframe(recon_df, use_container_width=True, hide_index=True)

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
            title="IEBC vs. ELOG ECVR Reconciliation Volume",
            template="plotly_white",
            height=290,
            margin=dict(l=10, r=10, t=40, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left"),
        )
        st.plotly_chart(fig_recon, use_container_width=True)

    # Interactive LaTeX Methodology Drawer
    with st.expander("Methodology & Mathematical Formulations", expanded=False):
        m1, m2 = st.columns(2)
        with m1:
            st.markdown("**1. Intra-Centre Stream Variance (Forensic Veracity)**")
            st.latex(r"\mu_c = \frac{1}{S_c} \sum_{j=1}^{S_c} v_{c,j}, \qquad \sigma_c^2 = \frac{1}{S_c} \sum_{j=1}^{S_c} (v_{c,j} - \mu_c)^2")
            st.caption("Multi-stream centres with zero variance (sigma_c^2 = 0.0) indicate exact integer-divisor allocations.")

            st.markdown("**2. Regional Transfer Pressure (%)**")
            st.latex(r"\text{Transfer Pressure}_i (\%) = \left(\frac{\text{Total Transfers}_i}{\text{New Enrolments}_i}\right) \times 100")

            st.markdown("**3. Kruskal-Wallis One-Way ANOVA on Ranks**")
            st.latex(r"H = \frac{12}{N(N+1)} \sum_{k=1}^{g} \frac{R_k^2}{n_k} - 3(N+1)")
        with m2:
            st.markdown("**4. Feature Standardization (Zero-Leakage Matrix)**")
            st.latex(r"z_{i,j} = \frac{x_{i,j} - \mu_j}{\sigma_j}")

            st.markdown("**5. SHAP Additive Feature Attribution**")
            st.latex(r"f(\mathbf{x}_c) = \phi_0 + \sum_{j=1}^{M} \phi_{c,j}")

            st.markdown("**6. LIME Local Surrogate Explanation**")
            st.latex(r"\xi(\mathbf{x}) = \arg\min_{g \in G} \mathcal{L}(f, g, \pi_{\mathbf{x}}) + \Omega(g)")
