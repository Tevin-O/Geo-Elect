"""Tab 3: County Search, Case Study, SHAP+LIME Explainability & 'What-If' Simulator."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import BOTTLENECK_STREAM_THRESHOLD, FEATURE_COLS, FEATURE_LABELS, PALETTE
from src.simulator import simulate_centre_intervention
from src.xai_engine import (
    compute_global_shap_summary,
    explain_single_centre_lime,
    explain_single_centre_shap,
    get_lime_explainer,
)


def render_xai_simulator_tab(
    df_filtered: pd.DataFrame,
    test_pred_df: pd.DataFrame,
    artifacts: dict[str, Any],
    benchmarks: dict[str, Any],
) -> None:
    """Render County/Centre Search, Smart Recommendations, SHAP+LIME, and What-If Simulator."""
    st.subheader("County Search, Case Study & 'What-If' Stream Simulator")
    st.markdown(
        "Search any of the **27,187 polling centres** to inspect why the calibrated AI flags it for crowding, "
        "download a **County Action Brief**, and simulate adding extra polling streams for August 2027."
    )

    if len(df_filtered) == 0:
        st.warning("No registration centres match the active global filters.")
        return

    # 1. Cascading Search (Defaults to Trans Nzoia -> Eugene Wamalwa Primary School when available)
    s1, s2, s3 = st.columns(3)
    counties = sorted(df_filtered["county_name"].unique().tolist())
    default_county_idx = counties.index("Trans Nzoia") if "Trans Nzoia" in counties else 0
    with s1:
        sel_county = st.selectbox("1. Select County", counties, index=default_county_idx)

    df_c = df_filtered[df_filtered["county_name"] == sel_county]
    consts = sorted(df_c["constituency_code"].unique().tolist())

    # Check if Eugene Wamalwa is in this county to default its constituency
    ew_rows = df_c[df_c["reg_centre_name"].str.contains("EUGENE WAMALWA", case=False, na=False)]
    default_const_idx = 0
    if len(ew_rows) > 0:
        ew_const = ew_rows.iloc[0]["constituency_code"]
        if ew_const in consts:
            default_const_idx = consts.index(ew_const)

    with s2:
        sel_const = st.selectbox("2. Select Constituency Code", consts, index=default_const_idx)

    df_cc = df_c[df_c["constituency_code"] == sel_const].sort_values("avg_voters_per_stream", ascending=False)
    centre_options = (
        df_cc["reg_centre_name"] + " (Code " + df_cc["reg_centre_code"].astype(str) + ")"
    ).tolist()
    default_centre_idx = next(
        (i for i, name in enumerate(centre_options) if "EUGENE WAMALWA" in name.upper()),
        0,
    )
    with s3:
        sel_label = st.selectbox("3. Select Polling Centre", centre_options, index=default_centre_idx)

    sel_idx = centre_options.index(sel_label)
    centre_row = df_cc.iloc[sel_idx]

    # Run Local SHAP & LIME with v1.1 calibrated probability model
    scaler = artifacts["scaler"]
    xgb_v11 = artifacts["xgb_v11_weighted"]
    cal_model = artifacts["xgb_v11_calibrated"]
    shap_explainer = artifacts["shap_explainer"]
    lime_explainer = get_lime_explainer(artifacts["lime_reference"])

    row_df = pd.DataFrame([centre_row[FEATURE_COLS].to_dict()])
    shap_res = explain_single_centre_shap(
        row_df, scaler, xgb_v11, shap_explainer, calibrated_model=cal_model
    )
    lime_df = explain_single_centre_lime(shap_res["X_scaled_row"], lime_explainer, cal_model)

    # KPI Summary Row
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Calibrated Bottleneck Risk",
        f"{shap_res['probability'] * 100:.1f}%",
        f"Actual: {centre_row['Risk_Status']}",
        delta_color="inverse" if shap_res["probability"] >= 0.25 else "normal",
        help="Isotonically calibrated probability (v1.1) that this centre exceeds 550 voters/stream.",
    )
    m2.metric(
        "Allocated Streams (2022)",
        f"{int(centre_row['total_streams_2022'])}",
        f"{int(centre_row['centre_total_voters_2022']):,} voters",
    )
    m3.metric(
        "Voters / Stream",
        f"{centre_row['avg_voters_per_stream']:.1f}",
        f"Veracity: {centre_row['Veracity_Status']}",
    )
    m4.metric(
        "County Transfer Pressure",
        f"{centre_row['Transfer_Pressure']:.2f}%",
        f"1km Nearby Schools: {int(centre_row['nearby_schools_1km'])}",
    )

    # Automated Smart Logistics Recommendation Card + County Action Brief Export
    total_voters = int(centre_row["centre_total_voters_2022"])
    base_streams = int(centre_row["total_streams_2022"])
    req_streams = int((total_voters // BOTTLENECK_STREAM_THRESHOLD) + 1)
    extra_needed = max(0, req_streams - base_streams)

    with st.container(border=True):
        rec_c1, rec_c2 = st.columns([2.4, 1.0])
        with rec_c1:
            if extra_needed > 0:
                new_vps = total_voters / (base_streams + extra_needed)
                st.markdown(
                    f"**Smart Logistics Recommendation for {centre_row['reg_centre_name']}:** "
                    f"Currently serving **{total_voters:,} voters** across **{base_streams} streams** "
                    f"(**{centre_row['avg_voters_per_stream']:.1f} voters/stream**). "
                    f"Adding **+{extra_needed} stream(s)** brings load down to **{new_vps:.1f} voters/stream** "
                    f"(below the {BOTTLENECK_STREAM_THRESHOLD} bottleneck threshold)."
                )
            else:
                st.markdown(
                    f"**Smart Logistics Recommendation for {centre_row['reg_centre_name']}:** "
                    f"Operating within safe capacity at **{centre_row['avg_voters_per_stream']:.1f} voters/stream** "
                    f"across **{base_streams} streams**. No emergency stream addition required."
                )
        with rec_c2:
            # Build downloadable County Action Brief CSV
            county_brief = df_c[df_c["Bottleneck_Risk"] == 1][
                [
                    "reg_centre_name",
                    "constituency_code",
                    "reg_centre_code",
                    "total_streams_2022",
                    "centre_total_voters_2022",
                    "avg_voters_per_stream",
                    "nearby_schools_1km",
                ]
            ].copy()
            county_brief["Recommended_Extra_Streams"] = (
                (county_brief["centre_total_voters_2022"] // BOTTLENECK_STREAM_THRESHOLD + 1)
                - county_brief["total_streams_2022"]
            ).clip(lower=1)
            county_brief = county_brief.sort_values("avg_voters_per_stream", ascending=False)
            st.download_button(
                label=f"Download {sel_county} Action Brief ({len(county_brief)} flagged)",
                data=county_brief.to_csv(index=False).encode("utf-8"),
                file_name=f"{sel_county.lower().replace(' ', '_')}_2027_action_brief.csv",
                mime="text/csv",
                width="stretch",
            )

    st.markdown("---")

    # 2. Interactive "What-If" Intervention Simulator
    st.markdown("#### Interactive 'What-If' Capacity Intervention Simulator")
    sim_c1, sim_c2, sim_c3 = st.columns(3)
    base_enrol = int(centre_row["Enrolments"])
    base_tp = float(centre_row["Transfer_Pressure"])

    with sim_c1:
        new_streams = st.slider(
            "Simulated Polling Streams (S_c)",
            min_value=1,
            max_value=max(25, base_streams + 10),
            value=base_streams,
            step=1,
            help="Slide right to simulate adding polling streams at this centre.",
        )
    with sim_c2:
        new_enrol = st.slider(
            "Simulated County Enrolments",
            min_value=max(1000, int(base_enrol * 0.5)),
            max_value=int(base_enrol * 1.5) + 1000,
            value=base_enrol,
            step=1000,
        )
    with sim_c3:
        new_tp = st.slider(
            "Simulated Transfer Pressure (%)",
            min_value=0.0,
            max_value=40.0,
            value=float(round(base_tp, 2)),
            step=0.25,
        )

    sim_res = simulate_centre_intervention(
        centre_row=centre_row,
        new_streams=new_streams,
        new_enrolments=new_enrol,
        new_transfer_pressure=new_tp,
        scaler=scaler,
        xgb_model=xgb_v11,
        shap_explainer=shap_explainer,
        calibrated_model=cal_model,
    )

    sk1, sk2, sk3 = st.columns(3)
    sk1.metric(
        "Baseline Bottleneck Prob",
        f"{sim_res['baseline_prob'] * 100:.1f}%",
        f"{sim_res['baseline_vps']:.1f} voters/stream",
    )
    delta_pp = sim_res["delta_prob"] * 100
    sk2.metric(
        "Projected Bottleneck Prob",
        f"{sim_res['projected_prob'] * 100:.1f}%",
        f"{delta_pp:+.1f} pp change",
        delta_color="inverse",
    )
    sk3.metric(
        "Projected Voters / Stream",
        f"{sim_res['projected_vps']:.1f}",
        "Safe (<550)" if sim_res["projected_vps"] < 550 else "Overcrowded (>=550)",
    )

    st.markdown("---")

    # 3. Local XAI (SHAP + LIME side-by-side)
    st.markdown(f"#### Why Did the Model Score {centre_row['reg_centre_name']} This Way? (SHAP & LIME)")
    l_col, r_col = st.columns(2)
    with l_col:
        cdf = shap_res["contributions"].copy()
        cdf["Direction"] = np.where(cdf["SHAP_Value"] >= 0, "Increases Risk", "Reduces Risk")
        fig_shap_local = px.bar(
            cdf,
            x="SHAP_Value",
            y="Label",
            color="Direction",
            orientation="h",
            title=f"SHAP Local Feature Contributions (Base = {shap_res['base_value']:.3f})",
            color_discrete_map={"Increases Risk": PALETTE["crimson"], "Reduces Risk": PALETTE["teal"]},
            template="plotly_white",
            height=350,
        )
        fig_shap_local.add_vline(x=0, line_color=PALETTE["muted_slate"], line_width=1)
        fig_shap_local.update_layout(
            margin=dict(l=10, r=10, t=55, b=55),
            yaxis_title="",
            legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_shap_local, config={"displayModeBar": True, "responsive": True})

    with r_col:
        ldf = lime_df.copy()
        ldf["Direction"] = np.where(ldf["Weight"] >= 0, "Increases Risk", "Reduces Risk")
        fig_lime = px.bar(
            ldf,
            x="Weight",
            y="Rule",
            color="Direction",
            orientation="h",
            title="LIME Local Linear Surrogate Explanation",
            color_discrete_map={"Increases Risk": PALETTE["crimson"], "Reduces Risk": PALETTE["teal"]},
            template="plotly_white",
            height=350,
        )
        fig_lime.add_vline(x=0, line_color=PALETTE["muted_slate"], line_width=1)
        fig_lime.update_layout(
            margin=dict(l=10, r=10, t=55, b=55),
            yaxis_title="",
            legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_lime, config={"displayModeBar": True, "responsive": True})

    with st.expander("How to Read SHAP & LIME Charts (Plain-English Guide)", expanded=False):
        st.markdown(
            "- **Red Bars (Increases Risk):** Factors pushing this polling centre toward overcrowding (e.g., too few streams, high county transfer pressure, or zero nearby schools within 1 km).\n"
            "- **Teal Bars (Reduces Risk):** Factors helping keep queues manageable (e.g., extra streams or nearby alternative centres).\n"
            "- **Permutation Importance (below):** Shows how much overall AI accuracy drops when each factor is scrambled—proving **allocated streams** and **ward centre density** are the #1 drivers of crowding."
        )

    # 4. Global Feature Drivers (Permutation Shuffle + Mean |SHAP|)
    st.markdown("#### Global Model Drivers Across All 27,187 Centres")
    g1, g2 = st.columns(2)
    with g1:
        perm_df = pd.DataFrame(benchmarks["permutation_importance"]).sort_values("AUC_Drop_Mean", ascending=True)
        fig_perm = px.bar(
            perm_df,
            x="AUC_Drop_Mean",
            y="Label",
            orientation="h",
            title="Permutation Shuffle Test (ROC-AUC Drop When Shuffled)",
            labels={"AUC_Drop_Mean": "Mean ROC-AUC Drop", "Label": ""},
            template="plotly_white",
            color_discrete_sequence=[PALETTE["amber"]],
            height=340,
        )
        fig_perm.update_layout(margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_perm, config={"displayModeBar": True, "responsive": True})

    with g2:
        global_df = compute_global_shap_summary(test_pred_df)
        fig_imp = px.bar(
            global_df,
            x="Mean_Abs_SHAP",
            y="Label",
            orientation="h",
            title="Global Mean |SHAP| Importance (Test Set, n=5,438)",
            labels={"Mean_Abs_SHAP": "Mean |SHAP Value| (log-odds)", "Label": ""},
            template="plotly_white",
            color_discrete_sequence=[PALETTE["navy"]],
            height=340,
        )
        fig_imp.update_layout(margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_imp, config={"displayModeBar": True, "responsive": True})
