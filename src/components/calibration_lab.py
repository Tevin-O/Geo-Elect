"""Tab 4: Model Performance & Dynamic Threshold Calibration Lab."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.analytics import compute_threshold_metrics
from src.components.styles import render_kpi_card
from src.config import PALETTE


def render_calibration_tab(test_pred_df: pd.DataFrame, benchmarks: dict[str, Any]) -> None:
    """Render ROC/PR curves, bias-variance table, and interactive tau threshold lab."""
    st.subheader("Model Performance & Dynamic Threshold Calibration Lab")
    st.markdown(
        f"Evaluated on the stratified 20% holdout test set (**n = {benchmarks['test_size']:,}**: "
        f"{benchmarks['test_negatives']:,} Normal Capacity, {benchmarks['test_positives']:,} Bottleneck Risk). "
        f"Tuned XGBoost 5-Fold CV ROC-AUC: **{benchmarks['xgb_cv_roc_auc']:.4f}**."
    )

    # Multi-model ROC & PR Curves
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
            height=380,
            margin=dict(l=10, r=10, t=40, b=10),
            legend=dict(font=dict(size=10), yanchor="bottom", y=0.02, xanchor="right", x=0.98),
        )
        st.plotly_chart(fig_roc, use_container_width=True)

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
            height=380,
            margin=dict(l=10, r=10, t=40, b=10),
            legend=dict(font=dict(size=10), yanchor="top", y=0.98, xanchor="right", x=0.98),
        )
        st.plotly_chart(fig_pr, use_container_width=True)

    with st.expander("Bias-Variance Diagnostic Benchmark Table", expanded=False):
        bench_df = pd.DataFrame(benchmarks["table"])
        st.dataframe(bench_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("#### Interactive Probability Threshold ($\\tau$) Calibration")
    st.markdown(
        "Adjust the classification cutoff $\\tau$ where $\\hat{y}_c = \\mathbb{I}(P(y_c=1 \\mid \\mathbf{x}_c) \\ge \\tau)$ "
        "to observe how lowering $\\tau$ recovers missed bottleneck centres (False Negatives) at the cost of extra inspections."
    )

    tau = st.slider(
        "Classification Threshold (tau)",
        min_value=0.10,
        max_value=0.80,
        value=0.50,
        step=0.01,
        help="Default 0.50 prioritizes precision; lowering tau increases bottleneck recall.",
    )

    metrics = compute_threshold_metrics(
        y_true=test_pred_df["y_true"].values,
        y_prob=test_pred_df["y_prob"].values,
        threshold=tau,
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Precision (Class 1)", f"{metrics['precision']:.2f}", f"FP = {metrics['fp']:,}", PALETTE["navy"])
    with k2:
        render_kpi_card("Recall (Class 1)", f"{metrics['recall']:.2f}", f"FN = {metrics['fn']:,} missed", PALETTE["crimson"])
    with k3:
        render_kpi_card("F1 Score", f"{metrics['f1']:.2f}", f"TP = {metrics['tp']:,} caught", PALETTE["teal"])
    with k4:
        render_kpi_card("Accuracy", f"{metrics['accuracy']:.4f}", f"TN = {metrics['tn']:,}", PALETTE["slate"])
    with k5:
        render_kpi_card("Flagged Share", f"{metrics['flagged_pct']:.1f}%", f"At tau = {tau:.2f}", PALETTE["amber"])

    # Confusion Matrix Heatmap
    cm_matrix = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    cm_text = [
        [f"TN: {metrics['tn']:,}", f"FP: {metrics['fp']:,}"],
        [f"FN: {metrics['fn']:,}", f"TP: {metrics['tp']:,}"],
    ]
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
        title=f"Holdout Test Confusion Matrix (n = {benchmarks['test_size']:,}, tau = {tau:.2f})",
        template="plotly_white",
        height=310,
        margin=dict(l=10, r=10, t=40, b=10),
        yaxis=dict(autorange="reversed"),
    )
    st.plotly_chart(fig_cm, use_container_width=True)
