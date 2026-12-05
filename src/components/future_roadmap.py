"""Tab 5: August 2027 General Election Case Study & v2.0 Research Roadmap."""

from __future__ import annotations

import streamlit as st


def render_future_works_tab() -> None:
    """Render August 2027 policy recommendations and the v2.0 technical research roadmap."""
    st.subheader("August 2027 General Election Case Study & v2.0 Research Roadmap")
    st.markdown(
        "Translating empirical bottleneck diagnostics into concrete pre-election operational actions "
        "and next-generation electoral engineering research."
    )

    # Part 1: Realistic August 2027 Election Recommendations
    st.markdown("#### 1. August 2027 Pre-Election Logistics Recommendations")
    rec_items = [
        (
            "1. Pre-Cycle Stream Reallocation (Q4 2026 - Q1 2027)",
            "Prioritize Tier-1 structural outliers (calibrated probability >= 0.45) and spatially isolated "
            "high-load centres (`nearby_schools_1km == 0`, such as Eugene Wamalwa Primary School in Trans Nzoia) "
            "for additional polling streams before voter register certification.",
        ),
        (
            "2. Dual-Track Transfer Surge Deployment",
            "Separate high-percentage transfer-shock counties (North Eastern 16.41%, Nairobi 12.93%, Central 12.44%) "
            "from high-volume expansion counties (Rift Valley 46,240 transfers across 14 counties) when sizing mobile "
            "registration kits and backup streams.",
        ),
        (
            "3. Forensic Register Audit Before Gazettement",
            "Flag and physically verify the 819 multi-stream centres exhibiting zero intra-centre stream variance "
            "(sigma^2 = 0.0, e.g., Kikuyu Township Primary School) during the statutory public register inspection window.",
        ),
        (
            "4. ASAL-Adjusted Risk Thresholds",
            "Apply lower alert cutoffs (tau = 0.20) and supplement OpenStreetMap with KNBS / satellite building "
            "footprints in ASAL frontier counties so sparse digital mapping never masks marginalized voters' queue risk.",
        ),
    ]

    r_col1, r_col2 = st.columns(2)
    for idx, (title, body) in enumerate(rec_items):
        target_col = r_col1 if idx % 2 == 0 else r_col2
        with target_col:
            with st.container(border=True):
                st.markdown(f"**{title}**")
                st.write(body)

    with st.expander("Why Do These Recommendations Matter for Everyday Voters?", expanded=False):
        st.markdown(
            "- **Shorter Queues:** Adding streams to isolated high-load schools directly cuts election-day wait times.\n"
            "- **Cleaner Voter Rolls:** Auditing zero-variance centres before gazettement ensures transparent, verifiable stream counts.\n"
            "- **Equal Access Everywhere:** Adjusting thresholds in ASAL counties ensures rural voters receive the same attention as urban hubs."
        )

    st.markdown("---")

    # Part 2: v2.0 Future Works Roadmap
    st.markdown("#### 2. Future Works & v2.0 Research Roadmap")
    roadmap_items = [
        {
            "Track": "1. Geospatial & Infrastructure",
            "Title": "Spatial Lag & Road-Network Accessibility Features",
            "Status": "Planned — v2.0",
            "Summary": (
                "Engineer k-nearest neighbor (k=5) spatial lag features capturing localized crowding spillover, "
                "distance to primary tarmac arteries (OpenStreetMap), and high-resolution ward population density "
                "from KNBS / WorldPop rasters."
            ),
            "Technical Spec": r"$\bar{y}_{\mathcal{N}_5(c)} = \frac{1}{5}\sum_{j \in \mathcal{N}_5(c)} \text{VotersPerStream}_j$",
        },
        {
            "Track": "2. Probabilistic Forecasting",
            "Title": "Continuous Quantile Regression (80% Prediction Intervals)",
            "Status": "Planned — v2.0",
            "Summary": (
                "Replace the hard binary cutoff (>= 550 voters/stream) with XGBoost quantile regression "
                "(objective='reg:quantileerror' at alpha in {0.10, 0.50, 0.90}) so borderline centres at 548 voters/stream "
                "are distinguished from severe outliers."
            ),
            "Technical Spec": r"$\hat{q}_{\alpha}(\mathbf{x}_c) = \arg\min_{q} \mathbb{E}[\rho_{\alpha}(Y_c - q) \mid \mathbf{X}=\mathbf{x}_c]$",
        },
        {
            "Track": "3. Reliability & Decision Theory",
            "Title": "Conformal Prediction & Multi-Region Calibration",
            "Status": "In Progress — v1.1 -> v2.0",
            "Summary": (
                "Extend isotonic probability calibration with split-conformal prediction sets and region-stratified "
                "reliability diagrams so a 0.70 risk score guarantees a 70% empirical overcrowding rate across both "
                "urban Nairobi and ASAL counties."
            ),
            "Technical Spec": r"$\mathbb{P}(Y_{n+1} \in \hat{C}(\mathbf{X}_{n+1})) \ge 1 - \alpha$",
        },
        {
            "Track": "4. Operations Research",
            "Title": "Biometric KIEMS Kit Failure & M/M/c Queueing Simulation",
            "Status": "Proposed — Operations",
            "Summary": (
                "Couple predicted voter turnout with an M/M/c stochastic queueing model parameterized by biometric "
                "verification latency and fallback alphanumeric register lookup delays to estimate peak wait times in minutes."
            ),
            "Technical Spec": r"$W_q = \frac{P_0 (\lambda/\mu)^c \rho}{c! (1-\rho)^2 \lambda}$",
        },
        {
            "Track": "5. Longitudinal Data Engineering",
            "Title": "Multi-Cycle Panel Linkage (2017 -> 2022 -> 2027)",
            "Status": "Proposed — Data Pipeline",
            "Summary": (
                "Construct a deterministic entity-resolution crosswalk matching polling station codes across multiple "
                "electoral cycles to separate chronic structural under-streaming from sudden pre-election transfer surges."
            ),
            "Technical Spec": "Fuzzy string + Haversine coordinate matching (< 150m radius)",
        },
        {
            "Track": "6. Low-Bandwidth Field Telemetry",
            "Title": "Offline USSD / SMS Polling Station Queue Reporting",
            "Status": "Proposed — Field Pilot",
            "Summary": (
                "Integrate a zero-data USSD/SMS reporting gateway enabling accredited observers to submit midday queue "
                "counts from low-connectivity wards, dynamically updating bottleneck risk scores in real time."
            ),
            "Technical Spec": "Event-driven ingestion pipeline -> live posterior risk update",
        },
    ]

    for item in roadmap_items:
        with st.container(border=True):
            top_left, top_right = st.columns([4, 1])
            top_left.markdown(f"**{item['Track']} — {item['Title']}**")
            top_right.caption(f"`{item['Status']}`")
            st.write(item["Summary"])
            st.caption(f"Formulation / Architecture: {item['Technical Spec']}")
