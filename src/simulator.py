"""Interactive 'What-If' capacity intervention simulator for polling centres."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.config import FEATURE_COLS
from src.xai_engine import explain_single_centre_shap


def simulate_centre_intervention(
    centre_row: pd.Series,
    new_streams: int,
    new_enrolments: int,
    new_transfer_pressure: float,
    scaler: Any,
    xgb_model: Any,
    shap_explainer: Any,
) -> dict[str, Any]:
    """Compare baseline vs. intervened bottleneck probability and SHAP drivers."""
    baseline_df = pd.DataFrame([centre_row[FEATURE_COLS].to_dict()])
    baseline_xai = explain_single_centre_shap(baseline_df, scaler, xgb_model, shap_explainer)

    intervened_dict = centre_row[FEATURE_COLS].to_dict()
    intervened_dict["total_streams_2022"] = int(new_streams)
    intervened_dict["Enrolments"] = int(new_enrolments)
    intervened_dict["Transfer_Pressure"] = float(new_transfer_pressure)

    intervened_df = pd.DataFrame([intervened_dict])
    intervened_xai = explain_single_centre_shap(intervened_df, scaler, xgb_model, shap_explainer)

    total_voters = float(centre_row["centre_total_voters_2022"])
    baseline_vps = total_voters / max(1, int(centre_row["total_streams_2022"]))
    projected_vps = total_voters / max(1, int(new_streams))

    return {
        "baseline_prob": baseline_xai["probability"],
        "projected_prob": intervened_xai["probability"],
        "delta_prob": intervened_xai["probability"] - baseline_xai["probability"],
        "baseline_vps": baseline_vps,
        "projected_vps": projected_vps,
        "baseline_shap": baseline_xai["contributions"],
        "projected_shap": intervened_xai["contributions"],
    }
