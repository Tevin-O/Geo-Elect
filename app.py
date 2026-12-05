"""Main Streamlit entry point for the Electoral Logistics, Data Veracity & Bottleneck Intelligence Platform."""

from __future__ import annotations

import streamlit as st

from src.components.calibration_lab import render_calibration_tab
from src.components.future_roadmap import render_future_works_tab
from src.components.geospatial import render_geospatial_tab
from src.components.governance import render_governance_tab
from src.components.overview import render_overview_tab
from src.components.styles import inject_editorial_css
from src.components.xai_simulator import render_xai_simulator_tab
from src.data_loader import (
    load_centres_data,
    load_county_geospatial,
    load_ml_artifacts,
    load_model_benchmarks,
    load_rally_catchments,
    load_test_eval_v11,
    load_test_predictions,
)
from src.security import (
    check_session_rate_limit,
    inject_seo_metadata,
    is_rogue_bot_request,
    render_404_page,
    render_boot_sequence,
    render_safe_error_screen,
)


def _run_dashboard() -> None:
    if is_rogue_bot_request():
        st.warning("Automated scraping and bot traffic are not permitted on this civic platform.")
        st.stop()

    if not check_session_rate_limit():
        st.warning("Rate limit reached. Please wait a few seconds before sending more requests.")
        st.stop()

    # Handle unknown ?page= routes with a clean 404 screen
    requested_page = st.query_params.get("page", "")
    if requested_page and requested_page not in {"home", "dashboard"}:
        render_404_page(requested_page)
        st.stop()

    render_boot_sequence(
        preload_steps=[
            (15, "[BOOT 1/6] Initializing Kenya Election Watch 2027 Civic Telemetry Engine...", None),
            (32, "[DATA 2/6] Mounting Gold-Layer IEBC Register (27,187 centres | 45,931 streams)...", load_centres_data),
            (50, "[GEO 3/6] Loading County Boundaries & 500m Rally Catchments (47 counties)...", lambda: (load_county_geospatial(), load_rally_catchments())),
            (68, "[ML-v1.1 4/6] Loading Isotonically Calibrated XGBoost & SHAP/LIME Artifacts...", load_ml_artifacts),
            (86, "[EVAL 5/6] Loading Holdout Test Benchmarks & Precomputed SHAP Values...", lambda: (load_test_eval_v11(), load_test_predictions(), load_model_benchmarks())),
            (100, "[READY 6/6] All datasets & models cached. Launching Dashboard...", None),
        ]
    )

    # Retrieve already-cached Gold Parquet, GeoJSON, and pre-serialized v1.1 ML artifacts
    df_centres = load_centres_data()
    gdf_counties, geojson_dict = load_county_geospatial()
    gdf_rally = load_rally_catchments()
    artifacts = load_ml_artifacts()
    eval_data = load_test_eval_v11()
    test_pred_df = load_test_predictions()
    benchmarks = load_model_benchmarks()

    # Presentation Welcome Banner
    st.markdown(
        """
        <div class="header-banner">
            <h2 style="margin:0;">Kenya Electoral Logistics, Data Veracity &amp; August 2027 Readiness Platform</h2>
            <p style="margin:0.35rem 0 0 0; color:#475569; font-size:0.94rem;">
                <strong>What this platform does:</strong> Audits <strong>27,187 IEBC registration centres</strong> (45,931 streams, 22.02M voters)
                reconciled against the April 2026 ECVR registration &amp; transfer snapshot, uses <strong>calibrated XGBoost (v1.1)</strong>
                to flag stations exceeding 550 voters/stream, and lets citizens, planners, and researchers test stream additions interactively.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("About This Platform & Live Presentation Guide (Start Here)", expanded=False):
        st.markdown(
            "1. **National Overview & Veracity (Tab 1):** View national totals, IEBC vs. ELOG reconciliation deltas, and the 819 zero-variance polling anomalies.\n"
            "2. **Maps & ECVR Sunburst (Tab 2):** Explore interactive regional/county choropleths, the hierarchical enrolment sunburst, and Kruskal-Wallis tests.\n"
            "3. **County Search & Simulator (Tab 3):** Search any county or polling centre (default: *Eugene Wamalwa Pri. Sch*), inspect SHAP & LIME drivers, download a County Action Brief, and simulate adding streams.\n"
            "4. **Calibration & Fairness Audit (Tab 4):** Test v1.1 threshold presets (`0.25`, `0.30`, `0.45`) and inspect ASAL vs. Urban/Agrarian recall equity.\n"
            "5. **August 2027 & v2.0 Roadmap (Tab 5):** Review actionable 2027 logistics recommendations and upcoming research extensions.\n"
            "6. **Privacy & Legal Compliance (Tab 6):** Read our Kenya Data Protection Act (2019) & Constitution Art. 38/81 compliance statement."
        )

    # Persistent Global Sidebar Filters
    with st.sidebar:
        st.header("Global Scope Filters")

        all_regions = sorted(df_centres["Region"].dropna().unique().tolist())
        sel_regions = st.multiselect(
            "Region",
            options=all_regions,
            default=all_regions,
            help="Filter all national KPIs, maps, and tables by Kenyan geographic region.",
        )
        active_regions = sel_regions if sel_regions else all_regions

        df_r = df_centres[df_centres["Region"].isin(active_regions)]
        avail_counties = sorted(df_r["county_name"].dropna().unique().tolist())
        sel_counties = st.multiselect(
            "County (optional)",
            options=avail_counties,
            default=[],
            help="Narrow down to one or more specific counties.",
        )

        df_rc = df_r[df_r["county_name"].isin(sel_counties)] if sel_counties else df_r
        avail_consts = sorted(df_rc["constituency_code"].dropna().unique().tolist())
        sel_consts = st.multiselect(
            "Constituency Code (optional)",
            options=avail_consts,
            default=[],
            help="Narrow down to specific Admin-2 constituency codes.",
        )

        risk_options = ["All Centres", "Bottleneck Risk (>=550)", "Normal Capacity (<550)"]
        sel_risk = st.radio(
            "Capacity Risk Status",
            options=risk_options,
            index=0,
            help="Filter by whether a centre exceeds the 550 voters/stream bottleneck threshold.",
        )

        st.markdown("---")
        st.caption(
            "Data Governance: Aggregated public polling & ECVR statistics. "
            "Zero PII processed (KDPA 2019 compliant); runtime inference uses pre-serialized v1.1 artifacts."
        )

    # Apply Global Filters
    df_filtered = df_rc[df_rc["constituency_code"].isin(sel_consts)] if sel_consts else df_rc
    if sel_risk != "All Centres":
        df_filtered = df_filtered[df_filtered["Risk_Status"] == sel_risk]

    # 6-Tab Public-Ready Architecture
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
        [
            "1. Overview & Veracity",
            "2. Maps & Sunburst",
            "3. County Search & Simulator",
            "4. Calibration & Fairness",
            "5. Aug 2027 & v2.0 Roadmap",
            "6. Privacy & Legal",
        ]
    )

    with tab1:
        render_overview_tab(df_filtered, df_centres)
    with tab2:
        render_geospatial_tab(df_filtered, gdf_counties, geojson_dict, gdf_rally)
    with tab3:
        render_xai_simulator_tab(df_filtered, test_pred_df, artifacts, benchmarks)
    with tab4:
        render_calibration_tab(eval_data, benchmarks)
    with tab5:
        render_future_works_tab()
    with tab6:
        render_governance_tab()


def main() -> None:
    st.set_page_config(
        page_title="Kenya Election Watch 2027 | IEBC Capacity & Readiness Platform",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_editorial_css()
    inject_seo_metadata()
    try:
        _run_dashboard()
    except Exception:
        render_safe_error_screen()


if __name__ == "__main__":
    main()
