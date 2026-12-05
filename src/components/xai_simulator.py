"""Tab 5: Explainable AI (SHAP & LIME) & 'What-If' Capacity Simulator."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.components.styles import render_kpi_card
from src.config import FEATURE_COLS, FEATURE_LABELS, PALETTE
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
) -> None:
    """Render Global SHAP, Local SHAP+LIME Inspector, and 'What-If' Capacity Simulator."""
    st.subheader("Explainable AI (SHAP & LIME) & 'What-If' Capacity Simulator")

    # 1. Global XAI Section
    st.markdown("#### 1. Global Feature Attribution (Precomputed Tuned XGBoost Test Set)")
    global_df = compute_global_shap_summary(test_pred_df)

    g1, g2 = st.columns([1.0, 1.2])
    with g1:
        fig_imp = px.bar(
            global_df,
            x="Mean_Abs_SHAP",
            y="Label",
            orientation="h",
            title="Global Mean |SHAP| Feature Importance",
            labels={"Mean_Abs_SHAP": "Mean |SHAP Value| (log-odds)", "Label": ""},
            template="plotly_white",
            color_discrete_sequence=[PALETTE["navy"]],
            height=340,
        )
        fig_imp.update_layout(margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_imp, use_container_width=True)

    with g2:
        # Interactive Beeswarm-style SHAP summary over a 600-point stratified sample
        sample_df = test_pred_df.sample(n=min(600, len(test_pred_df)), random_state=42)
        bee_rows = []
        for col in global_df["Feature"].tolist():
            vals = sample_df[col].astype(float)
            norm_vals = (vals - vals.min()) / (vals.max() - vals.min() + 1e-9)
            rng = np.random.default_rng(42)
            jitter = rng.uniform(-0.22, 0.22, size=len(sample_df))
            for sv, nv, j in zip(sample_df[f"shap_{col}"].values, norm_vals.values, jitter):
                bee_rows.append(
                    {
                        "Feature": FEATURE_LABELS.get(col, col),
                        "SHAP_Value": float(sv),
                        "Normalized_Feature_Value": float(nv),
                        "Jitter": float(j),
                    }
                )
        bee_df = pd.DataFrame(bee_rows)
        fig_bee = px.scatter(
            bee_df,
            x="SHAP_Value",
            y="Feature",
            color="Normalized_Feature_Value",
            color_continuous_scale="RdBu_r",
            title="SHAP Summary Beeswarm (Sampled Test Centres, n=600)",
            labels={"SHAP_Value": "SHAP Impact on Bottleneck Risk (log-odds)", "Feature": ""},
            template="plotly_white",
            height=340,
            opacity=0.72,
        )
        fig_bee.add_vline(x=0, line_dash="dash", line_color=PALETTE["muted_slate"])
        fig_bee.update_layout(margin=dict(l=10, r=10, t=40, b=10), coloraxis_colorbar_title="Feature<br>Level")
        st.plotly_chart(fig_bee, use_container_width=True)

    st.markdown("---")

    # 2. Local XAI Inspector
    st.markdown("#### 2. Local Registration Centre Inspector (SHAP & LIME)")
    if len(df_filtered) == 0:
        st.warning("No registration centres match the active global filters.")
        return

    s1, s2, s3 = st.columns(3)
    with s1:
        counties = sorted(df_filtered["county_name"].unique().tolist())
        sel_county = st.selectbox("Select County", counties, index=0)
    df_c = df_filtered[df_filtered["county_name"] == sel_county]
    with s2:
        consts = sorted(df_c["constituency_code"].unique().tolist())
        sel_const = st.selectbox("Select Constituency Code", consts, index=0)
    df_cc = df_c[df_c["constituency_code"] == sel_const].sort_values("avg_voters_per_stream", ascending=False)
    with s3:
        centre_options = (
            df_cc["reg_centre_name"] + " (Code " + df_cc["reg_centre_code"].astype(str) + ")"
        ).tolist()
        sel_label = st.selectbox("Select Registration Centre", centre_options, index=0)

    sel_idx = centre_options.index(sel_label)
    centre_row = df_cc.iloc[sel_idx]

    # Run Local SHAP & LIME
    scaler = artifacts["scaler"]
    xgb_model = artifacts["xgb_model"]
    shap_explainer = artifacts["shap_explainer"]
    lime_explainer = get_lime_explainer(artifacts["lime_reference"])

    row_df = pd.DataFrame([centre_row[FEATURE_COLS].to_dict()])
    shap_res = explain_single_centre_shap(row_df, scaler, xgb_model, shap_explainer)
    lime_df = explain_single_centre_lime(shap_res["X_scaled_row"], lime_explainer, xgb_model)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card(
            "Predicted Bottleneck Prob",
            f"{shap_res['probability'] * 100:.1f}%",
            f"Actual: {centre_row['Risk_Status']}",
            PALETTE["crimson"] if shap_res["probability"] >= 0.5 else PALETTE["teal"],
        )
    with m2:
        render_kpi_card(
            "Allocated Streams",
            f"{int(centre_row['total_streams_2022'])}",
            f"{int(centre_row['centre_total_voters_2022']):,} voters",
            PALETTE["navy"],
        )
    with m3:
        render_kpi_card(
            "Voters / Stream",
            f"{centre_row['avg_voters_per_stream']:.1f}",
            f"Veracity: {centre_row['Veracity_Status']}",
            PALETTE["amber"] if centre_row["is_zero_var_anomaly"] else PALETTE["slate"],
        )
    with m4:
        render_kpi_card(
            "County Transfer Pressure",
            f"{centre_row['Transfer_Pressure']:.2f}%",
            f"1km Schools: {int(centre_row['nearby_schools_1km'])}",
            PALETTE["slate"],
        )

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
            title=f"SHAP Local Contribution (Base = {shap_res['base_value']:.3f})",
            color_discrete_map={"Increases Risk": PALETTE["crimson"], "Reduces Risk": PALETTE["teal"]},
            template="plotly_white",
            height=340,
        )
        fig_shap_local.add_vline(x=0, line_color=PALETTE["muted_slate"], line_width=1)
        fig_shap_local.update_layout(margin=dict(l=10, r=10, t=40, b=10), yaxis_title="")
        st.plotly_chart(fig_shap_local, use_container_width=True)

    with r_col:
        ldf = lime_df.copy()
        ldf["Direction"] = np.where(ldf["Weight"] >= 0, "Increases Risk", "Reduces Risk")
        fig_lime = px.bar(
            ldf,
            x="Weight",
            y="Rule",
            color="Direction",
            orientation="h",
            title="LIME Local Linear Surrogate Weights",
            color_discrete_map={"Increases Risk": PALETTE["crimson"], "Reduces Risk": PALETTE["teal"]},
            template="plotly_white",
            height=340,
        )
        fig_lime.add_vline(x=0, line_color=PALETTE["muted_slate"], line_width=1)
        fig_lime.update_layout(margin=dict(l=10, r=10, t=40, b=10), yaxis_title="")
        st.plotly_chart(fig_lime, use_container_width=True)

    st.markdown("---")

    # 3. Interactive "What-If" Intervention Simulator
    st.markdown("#### 3. Interactive 'What-If' Capacity Intervention Simulator")
    st.markdown(
        "Simulate adding polling streams or adjusting county-level enrolment/transfer pressure for "
        f"**{centre_row['reg_centre_name']}** to observe real-time changes in bottleneck probability $\\Delta P(y=1)$."
    )

    sim_c1, sim_c2, sim_c3 = st.columns(3)
    base_streams = int(centre_row["total_streams_2022"])
    base_enrol = int(centre_row["Enrolments"])
    base_tp = float(centre_row["Transfer_Pressure"])

    with sim_c1:
        new_streams = st.slider(
            "Simulated Polling Streams (S_c)",
            min_value=1,
            max_value=max(25, base_streams + 10),
            value=base_streams,
            step=1,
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
        xgb_model=xgb_model,
        shap_explainer=shap_explainer,
    )

    sk1, sk2, sk3 = st.columns(3)
    with sk1:
        render_kpi_card(
            "Baseline Bottleneck Prob",
            f"{sim_res['baseline_prob'] * 100:.1f}%",
            f"{sim_res['baseline_vps']:.1f} voters/stream",
            PALETTE["slate"],
        )
    with sk2:
        delta_pp = sim_res["delta_prob"] * 100
        render_kpi_card(
            "Projected Bottleneck Prob",
            f"{sim_res['projected_prob'] * 100:.1f}%",
            f"Delta: {delta_pp:+.1f} pp",
            PALETTE["teal"] if delta_pp <= 0 else PALETTE["crimson"],
        )
    with sk3:
        render_kpi_card(
            "Projected Voters / Stream",
            f"{sim_res['projected_vps']:.1f}",
            "Below 550 threshold" if sim_res["projected_vps"] < 550 else "Exceeds 550 threshold",
            PALETTE["teal"] if sim_res["projected_vps"] < 550 else PALETTE["crimson"],
        )

    # Side-by-side Baseline vs Projected SHAP comparison
    comp_df = sim_res["baseline_shap"][["Label", "SHAP_Value"]].rename(columns={"SHAP_Value": "Baseline SHAP"}).merge(
        sim_res["projected_shap"][["Label", "SHAP_Value"]].rename(columns={"SHAP_Value": "Projected SHAP"}),
        on="Label",
    )
    fig_comp = go.Figure(
        data=[
            go.Bar(name="Baseline SHAP", y=comp_df["Label"], x=comp_df["Baseline SHAP"], orientation="h", marker_color=PALETTE["slate"]),
            go.Bar(name="Projected SHAP", y=comp_df["Label"], x=comp_df["Projected SHAP"], orientation="h", marker_color=PALETTE["teal"]),
        ]
    )
    fig_comp.update_layout(
        barmode="group",
        title="Baseline vs. Intervened SHAP Feature Contributions",
        template="plotly_white",
        height=320,
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left"),
    )
    st.plotly_chart(fig_comp, use_container_width=True)
