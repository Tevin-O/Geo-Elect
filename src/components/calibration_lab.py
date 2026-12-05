"""Tab 4: Model Performance, Calibration (v1.1) & Algorithmic Fairness Audit."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import brier_score_loss, confusion_matrix, precision_recall_fscore_support

from src.config import PALETTE


def render_calibration_tab(
    eval_data: dict[str, np.ndarray],
    benchmarks: dict[str, Any],
) -> None:
    """Render v1.1 Calibration Lab, threshold presets, ROC/PR curves, and ASAL Fairness Audit."""
    st.subheader("Model Calibration (v1.1) & Algorithmic Fairness Audit")

    v11 = benchmarks["v11_metrics"]
    brier_before = float(brier_score_loss(eval_data["y_test"], eval_data["raw_probs"]))
    brier_after = float(brier_score_loss(eval_data["y_test"], eval_data["cal_probs"]))

    # What's New in v1.1 Changelog
    with st.expander("What's New in Model v1.1 (Class Weighting + Isotonic Calibration)", expanded=True):
        c1, c2, c3 = st.columns(3)
        c1.metric(
            label="Class Imbalance Weighting",
            value=f"scale_pos_weight = {v11['pos_weight']}",
            delta="Penalizes missed bottlenecks ~2.8x",
            help="Rebalances the 73.6% vs 26.4% class split so XGBoost actively learns minority bottleneck splits.",
        )
        c2.metric(
            label="Probability Calibration (Isotonic)",
            value=f"Brier: {brier_after:.4f}",
            delta=f"{brier_after - brier_before:+.4f} (-{v11['brier_reduction_pct']}% error)",
            delta_color="inverse",
            help="Lower Brier Score means predicted percentages match real-world overcrowding rates.",
        )
        c3.metric(
            label="Recommended Operational Cutoff",
            value="tau = 0.25 (F1-Optimal)",
            delta="Boosts Recall from 24% (v1.0) to ~67%",
            help="Lowering the alert threshold catches more overcrowded centres before election day.",
        )

    st.markdown("#### Interactive Decision Threshold (tau) & Operational Presets")

    if "calib_tau" not in st.session_state:
        st.session_state["calib_tau"] = 0.25

    p1, p2, p3 = st.columns(3)
    if p1.button("F1-Optimal (tau = 0.25)", width="stretch"):
        st.session_state["calib_tau"] = 0.25
    if p2.button("Balanced Capacity (tau = 0.30)", width="stretch"):
        st.session_state["calib_tau"] = 0.30
    if p3.button("Tier-1 Emergency Audit (tau = 0.45)", width="stretch"):
        st.session_state["calib_tau"] = 0.45

    col_ctrl1, col_ctrl2 = st.columns([2, 1])
    with col_ctrl1:
        tau = st.slider(
            "Classification Probability Threshold (tau)",
            min_value=0.15,
            max_value=0.65,
            step=0.01,
            key="calib_tau",
            help="Lower tau catches more overcrowded stations (higher recall); higher tau reduces false alarms.",
        )
    with col_ctrl2:
        prob_mode = st.radio(
            "Probability Engine",
            options=["Calibrated (Isotonic v1.1)", "Raw Weighted XGBoost (v1.1)"],
            index=0,
        )

    probs = eval_data["cal_probs"] if "Calibrated" in prob_mode else eval_data["raw_probs"]
    y_true = eval_data["y_test"]
    y_pred = (probs >= tau).astype(int)

    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Bottleneck Recall (Sensitivity)", f"{rec:.1%}", f"{tp:,} / {tp + fn:,} caught")
    m2.metric("Alarm Precision", f"{prec:.1%}", f"{fp:,} false alarms")
    m3.metric("F1-Score", f"{f1:.3f}", f"{tp + fp:,} flagged centres")
    m4.metric("Missed Bottlenecks (FN)", f"{fn:,}", delta=f"{fn - 1088:+,} vs v1.0 default", delta_color="inverse")

    # Confusion Matrix + Threshold Sweep
    cm_col, sweep_col = st.columns([1.0, 1.15])
    with cm_col:
        cm_matrix = np.array([[tn, fp], [fn, tp]])
        cm_text = [[f"TN: {tn:,}", f"FP: {fp:,}"], [f"FN: {fn:,}", f"TP: {tp:,}"]]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm_matrix,
                x=["Predicted Normal (0)", "Predicted Bottleneck (1)"],
                y=["Actual Normal (0)", "Actual Bottleneck (1)"],
                text=cm_text,
                texttemplate="%{text}",
                textfont={"size": 15},
                colorscale="Blues",
                showscale=False,
            )
        )
        fig_cm.update_layout(
            title=f"Holdout Test Confusion Matrix (n={len(y_true):,}, tau={tau:.2f})",
            template="plotly_white",
            height=330,
            margin=dict(l=10, r=10, t=45, b=10),
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig_cm, config={"displayModeBar": True, "responsive": True})

    with sweep_col:
        st.markdown("**Threshold Sweep Summary (Calibrated v1.1)**")
        sweep_df = pd.DataFrame(benchmarks["threshold_sweep"])
        st.dataframe(sweep_df, width="stretch", hide_index=True)

    st.markdown("---")

    # Multi-model ROC & PR Curves
    st.markdown("#### Multi-Model ROC-AUC & Precision-Recall Benchmarks")
    c_roc, c_pr = st.columns(2)
    with c_roc:
        fig_roc = go.Figure()
        for model_name, curve in benchmarks["roc_curves"].items():
            width = 3 if "XGBoost" in model_name else 1.6
            fig_roc.add_trace(
                go.Scatter(
                    x=curve["fpr"],
                    y=curve["tpr"],
                    mode="lines",
                    name=f"{model_name} (AUC={curve['auc']:.4f})",
                    line=dict(width=width),
                )
            )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random Chance",
                line=dict(dash="dash", color=PALETTE["muted_slate"], width=1),
            )
        )
        fig_roc.update_layout(
            title="ROC-AUC Multi-Model Comparison",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            template="plotly_white",
            height=370,
            margin=dict(l=10, r=10, t=45, b=10),
            legend=dict(font=dict(size=10), yanchor="bottom", y=0.02, xanchor="right", x=0.98),
        )
        st.plotly_chart(fig_roc, config={"displayModeBar": True, "responsive": True})

    with c_pr:
        fig_pr = go.Figure()
        for model_name, curve in benchmarks["pr_curves"].items():
            width = 3 if "XGBoost" in model_name else 1.6
            fig_pr.add_trace(
                go.Scatter(
                    x=curve["recall"],
                    y=curve["precision"],
                    mode="lines",
                    name=model_name,
                    line=dict(width=width),
                )
            )
        fig_pr.update_layout(
            title="Precision-Recall Trade-Off Curve",
            xaxis_title="Recall (Sensitivity)",
            yaxis_title="Precision",
            template="plotly_white",
            height=370,
            margin=dict(l=10, r=10, t=45, b=10),
            legend=dict(font=dict(size=10), yanchor="top", y=0.98, xanchor="right", x=0.98),
        )
        st.plotly_chart(fig_pr, config={"displayModeBar": True, "responsive": True})

    with st.expander("Bias-Variance Diagnostic Benchmark Table", expanded=False):
        st.dataframe(pd.DataFrame(benchmarks["table"]), width="stretch", hide_index=True)

    st.markdown("---")

    # Algorithmic Equity & Spatial Bias Audit (ASAL vs. Urban/Agrarian)
    st.markdown("#### Algorithmic Equity & Spatial Bias Audit (ASAL Frontier vs. Urban/Agrarian)")
    st.markdown(
        "Because OpenStreetMap (OSM) infrastructure mapping is sparser in Arid & Semi-Arid Lands (ASAL), "
        "using an uncalibrated national cutoff systematically under-detects overcrowded stations in marginalized counties."
    )
    asal_df = pd.DataFrame(benchmarks["asal_audit"])
    a1, a2 = st.columns([1.15, 1.0])
    with a1:
        st.dataframe(asal_df, width="stretch", hide_index=True)
    with a2:
        melted = asal_df.melt(
            id_vars=["Zone"],
            value_vars=[
                "Uncalibrated_v10_Recall_Pct",
                "Calibrated_v11_Recall_025_Pct",
                "Calibrated_v11_Recall_020_Pct",
            ],
            var_name="Model_Setting",
            value_name="Recall_Pct",
        )
        melted["Model_Setting"] = melted["Model_Setting"].replace(
            {
                "Uncalibrated_v10_Recall_Pct": "v1.0 Default (tau=0.50)",
                "Calibrated_v11_Recall_025_Pct": "v1.1 Calibrated (tau=0.25)",
                "Calibrated_v11_Recall_020_Pct": "v1.1 ASAL Equity (tau=0.20)",
            }
        )
        fig_asal = px.bar(
            melted,
            x="Zone",
            y="Recall_Pct",
            color="Model_Setting",
            barmode="group",
            title="Bottleneck Detection Recall by Region Type (%)",
            labels={"Recall_Pct": "Recall (%)"},
            color_discrete_sequence=[PALETTE["crimson"], PALETTE["navy"], PALETTE["teal"]],
            template="plotly_white",
            height=320,
        )
        fig_asal.update_layout(
            margin=dict(l=10, r=10, t=50, b=60),
            legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_asal, config={"displayModeBar": True, "responsive": True})

    with st.expander("What Do These Calibration & Fairness Metrics Mean?", expanded=False):
        st.markdown(
            "- **Brier Score (`0.1600`):** Measures how trustworthy the risk percentage is (lower is better; `0.0` is perfect).\n"
            "- **Recall vs. Precision:** Recall is the share of truly overcrowded stations we catch; Precision is how often an alert is a genuine bottleneck.\n"
            "- **ASAL Fairness Gap:** Because rural ASAL counties have 3x sparser OpenStreetMap coverage, lowering the alert threshold (`tau = 0.20`) prevents marginalized voters from being overlooked."
        )
