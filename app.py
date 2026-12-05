"""Main Streamlit entry point for the Electoral Logistics, Data Veracity & Bottleneck Intelligence Platform."""

from __future__ import annotations

import streamlit as st

from src.components.calibration_lab import render_calibration_tab
from src.components.geospatial import render_geospatial_tab
from src.components.overview import render_overview_tab
from src.components.styles import inject_editorial_css
from src.components.veracity_audit import render_veracity_tab
from src.components.xai_simulator import render_xai_simulator_tab
from src.data_loader import (
    load_centres_data,
    load_county_geospatial,
    load_ml_artifacts,
    load_model_benchmarks,
    load_rally_catchments,
    load_test_predictions,
)


def main() -> None:
    st.set_page_config(
        page_title="Electoral Logistics & Bottleneck Intelligence Platform",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_editorial_css()

    # Load Gold Parquet, GeoJSON, and pre-serialized ML artifacts (zero-retrain runtime)
    df_centres = load_centres_data()
    gdf_counties, geojson_dict = load_county_geospatial()
    gdf_rally = load_rally_catchments()
    artifacts = load_ml_artifacts()
    test_pred_df = load_test_predictions()
    benchmarks = load_model_benchmarks()

    # Header Banner
    st.markdown(
        """
        <div class="header-banner">
            <h2 style="margin:0;">Electoral Logistics, Data Veracity & Bottleneck Intelligence Platform</h2>
            <p style="margin:0.25rem 0 0 0; color:#475569; font-size:0.92rem;">
                Zero-Leakage XGBoost Bottleneck Risk Engine | SHAP &amp; LIME Explainability | Forensic Stream Veracity Audit
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Persistent Global Sidebar Filters
    with st.sidebar:
        st.header("Global Scope Filters")

        all_regions = sorted(df_centres["Region"].dropna().unique().tolist())
        sel_regions = st.multiselect("Region", options=all_regions, default=all_regions)
        active_regions = sel_regions if sel_regions else all_regions

        df_r = df_centres[df_centres["Region"].isin(active_regions)]
        avail_counties = sorted(df_r["county_name"].dropna().unique().tolist())
        sel_counties = st.multiselect("County (optional)", options=avail_counties, default=[])

        df_rc = df_r[df_r["county_name"].isin(sel_counties)] if sel_counties else df_r
        avail_consts = sorted(df_rc["constituency_code"].dropna().unique().tolist())
        sel_consts = st.multiselect("Constituency Code (optional)", options=avail_consts, default=[])

        risk_options = ["All Centres", "Bottleneck Risk (>=550)", "Normal Capacity (<550)"]
        sel_risk = st.radio("Risk Status", options=risk_options, index=0)

        st.markdown("---")
        st.caption(
            "Data Governance: Aggregated public polling & ECVR statistics. "
            "Zero PII processed; all runtime ML inference uses pre-serialized artifacts."
        )

    # Apply Global Filters
    df_filtered = df_rc[df_rc["constituency_code"].isin(sel_consts)] if sel_consts else df_rc
    if sel_risk != "All Centres":
        df_filtered = df_filtered[df_filtered["Risk_Status"] == sel_risk]

    # 5-Tab Analytical Workspace
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Executive Overview",
            "Forensic Veracity Audit",
            "Geospatial & Transfer Pressure",
            "Threshold Calibration Lab",
            "Explainable AI & Simulator",
        ]
    )

    with tab1:
        render_overview_tab(df_filtered, df_centres)
    with tab2:
        render_veracity_tab(df_filtered)
    with tab3:
        render_geospatial_tab(df_filtered, gdf_counties, geojson_dict, gdf_rally)
    with tab4:
        render_calibration_tab(test_pred_df, benchmarks)
    with tab5:
        render_xai_simulator_tab(df_filtered, test_pred_df, artifacts)


if __name__ == "__main__":
    main()
