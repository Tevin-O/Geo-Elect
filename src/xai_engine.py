"""Explainable AI (SHAP & LIME) engine for global and local bottleneck attributions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from lime.lime_tabular import LimeTabularExplainer

from src.config import FEATURE_COLS, FEATURE_LABELS, RANDOM_STATE


@st.cache_resource(show_spinner=False)
def get_lime_explainer(_lime_reference: dict[str, Any]) -> LimeTabularExplainer:
    """Build and cache a LIME TabularExplainer from the serialized training reference."""
    return LimeTabularExplainer(
        training_data=_lime_reference["X_train_scaled_sample"],
        feature_names=[FEATURE_LABELS.get(c, c) for c in _lime_reference["feature_names"]],
        class_names=_lime_reference["class_names"],
        mode="classification",
        random_state=RANDOM_STATE,
    )


def compute_global_shap_summary(test_pred_df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean absolute SHAP importance across the 5,438 holdout test centres."""
    rows = []
    for col in FEATURE_COLS:
        shap_col = f"shap_{col}"
        vals = test_pred_df[shap_col].values
        rows.append(
            {
                "Feature": col,
                "Label": FEATURE_LABELS.get(col, col),
                "Mean_Abs_SHAP": float(np.mean(np.abs(vals))),
                "Mean_SHAP": float(np.mean(vals)),
            }
        )
    return pd.DataFrame(rows).sort_values("Mean_Abs_SHAP", ascending=True)


def explain_single_centre_shap(
    row_features: pd.DataFrame,
    scaler: Any,
    xgb_model: Any,
    shap_explainer: Any,
    calibrated_model: Any | None = None,
) -> dict[str, Any]:
    """Compute predicted probability, base value, and exact SHAP contributions for 1 centre."""
    X_raw = row_features[FEATURE_COLS]
    X_scaled = scaler.transform(X_raw)
    prob_model = calibrated_model if calibrated_model is not None else xgb_model
    prob = float(prob_model.predict_proba(X_scaled)[0, 1])

    shap_vals = shap_explainer.shap_values(X_scaled)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    shap_vec = np.asarray(shap_vals).reshape(-1)
    base_val = float(np.atleast_1d(shap_explainer.expected_value)[-1])

    contrib_df = pd.DataFrame(
        {
            "Feature": FEATURE_COLS,
            "Label": [FEATURE_LABELS.get(c, c) for c in FEATURE_COLS],
            "Raw_Value": [float(X_raw.iloc[0][c]) for c in FEATURE_COLS],
            "SHAP_Value": shap_vec,
        }
    ).sort_values("SHAP_Value", key=lambda s: np.abs(s), ascending=True)

    return {
        "probability": prob,
        "base_value": base_val,
        "prediction_log_odds": float(base_val + shap_vec.sum()),
        "contributions": contrib_df,
        "X_scaled_row": X_scaled[0],
    }


def explain_single_centre_lime(
    X_scaled_row: np.ndarray,
    lime_explainer: LimeTabularExplainer,
    prob_model: Any,
    num_features: int = 7,
) -> pd.DataFrame:
    """Compute local linear surrogate weights via LIME for a single scaled centre."""
    explanation = lime_explainer.explain_instance(
        data_row=X_scaled_row,
        predict_fn=prob_model.predict_proba,
        num_features=num_features,
    )
    items = explanation.as_list()
    df_lime = pd.DataFrame(items, columns=["Rule", "Weight"])
    df_lime = df_lime.sort_values("Weight", key=lambda s: np.abs(s), ascending=True)
    return df_lime
