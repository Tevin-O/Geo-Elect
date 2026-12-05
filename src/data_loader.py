"""Deterministic data loading, schema validation, and artifact caching."""

from __future__ import annotations

import json
from typing import Any

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    BENCHMARKS_PATH,
    BOTTLENECK_STREAM_THRESHOLD,
    COUNTY_GEOJSON_PATH,
    FEATURE_COLS,
    LIME_REFERENCE_PATH,
    PARQUET_PATH,
    RALLY_GEOJSON_PATH,
    SCALER_PATH,
    SHAP_EXPLAINER_PATH,
    TARGET_COL,
    TEST_EVAL_V11_PATH,
    TEST_PREDICTIONS_PATH,
    XGB_MODEL_PATH,
    XGB_V11_CALIBRATED_PATH,
    XGB_V11_WEIGHTED_PATH,
)

REQUIRED_PARQUET_COLS = set(FEATURE_COLS) | {
    "county_code",
    "county_name",
    "constituency_code",
    "ward_code",
    "reg_centre_code",
    "reg_centre_name",
    "centre_total_voters_2022",
    "avg_voters_per_stream",
    "stream_variance",
    "Region",
    TARGET_COL,
}


def _normalize_county_key(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.upper()
        .replace(
            {
                "NAIROBI CITY": "NAIROBI",
                "THARAKA - NITHI": "THARAKA NITHI",
                "THARAKA-NITHI": "THARAKA NITHI",
                "ELGEYO MARAKWET": "ELGEYO-MARAKWET",
            }
        )
    )


@st.cache_data(show_spinner=False)
def load_centres_data() -> pd.DataFrame:
    """Load and validate the 27,187-centre Gold Parquet dataset."""
    df = pd.read_parquet(PARQUET_PATH)
    missing = REQUIRED_PARQUET_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Parquet schema missing required columns: {sorted(missing)}")

    df = df.copy()
    df["avg_voters_per_stream"] = df["avg_voters_per_stream"].round(1)
    df["stream_variance"] = df["stream_variance"].fillna(0.0).round(2)
    df["Transfer_Pressure"] = df["Transfer_Pressure"].round(2)
    df["county_key"] = _normalize_county_key(df["county_gis"] if "county_gis" in df.columns else df["county_name"])

    df["is_zero_var_anomaly"] = (df["total_streams_2022"] > 2) & (df["stream_variance"] == 0.0)
    df["is_high_crowding"] = df["avg_voters_per_stream"] >= BOTTLENECK_STREAM_THRESHOLD
    df["Veracity_Status"] = df["is_zero_var_anomaly"].map(
        {True: "Synthetic Anomaly (0 Var)", False: "Organic Variance"}
    )
    df["Risk_Status"] = df[TARGET_COL].map({1: "Bottleneck Risk (>=550)", 0: "Normal Capacity (<550)"})
    return df


@st.cache_data(show_spinner=False)
def load_county_geospatial() -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    """Load the county-level GeoJSON polygons and derived metrics."""
    gdf = gpd.read_file(COUNTY_GEOJSON_PATH)
    pcode_col = next((c for c in ["adm1_pcode", "ADM1_PCODE", "pcode", "PCODE"] if c in gdf.columns), None)
    if pcode_col:
        gdf = gdf.set_index(pcode_col)
    else:
        gdf["temp_id"] = gdf.index.astype(str)
        gdf = gdf.set_index("temp_id")

    if "Transfer_Pressure" not in gdf.columns:
        total_act = gdf["Enrolments"] + gdf["Transfers"]
        gdf["Transfer_Pressure"] = ((gdf["Transfers"] / total_act) * 100).round(2)
    else:
        gdf["Transfer_Pressure"] = gdf["Transfer_Pressure"].round(2)

    gdf["county_key"] = _normalize_county_key(gdf["County"])
    geojson_dict = json.loads(gdf.geometry.to_json())
    return gdf, geojson_dict


@st.cache_data(show_spinner=False)
def load_rally_catchments() -> gpd.GeoDataFrame:
    """Load 500m rally catchment hubs with projected centroids."""
    gdf_rally = gpd.read_file(RALLY_GEOJSON_PATH)
    centroids_wgs84 = gdf_rally.to_crs(epsg=32737).geometry.centroid.to_crs(epsg=4326)
    gdf_rally["lat"] = centroids_wgs84.y
    gdf_rally["lon"] = centroids_wgs84.x
    gdf_rally["county_key"] = _normalize_county_key(gdf_rally["county_name"])
    return gdf_rally


@st.cache_resource(show_spinner=False)
def load_ml_artifacts() -> dict[str, Any]:
    """Load pre-serialized v1.0 & v1.1 models, scaler, SHAP explainer, and LIME reference."""
    required = [
        SCALER_PATH,
        XGB_MODEL_PATH,
        XGB_V11_WEIGHTED_PATH,
        XGB_V11_CALIBRATED_PATH,
        SHAP_EXPLAINER_PATH,
        LIME_REFERENCE_PATH,
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing serialized model artifacts: {missing}. Run `python scripts/export_artifacts.py` first."
        )

    return {
        "scaler": joblib.load(SCALER_PATH),
        "xgb_model": joblib.load(XGB_MODEL_PATH),
        "xgb_v11_weighted": joblib.load(XGB_V11_WEIGHTED_PATH),
        "xgb_v11_calibrated": joblib.load(XGB_V11_CALIBRATED_PATH),
        "shap_explainer": joblib.load(SHAP_EXPLAINER_PATH),
        "lime_reference": joblib.load(LIME_REFERENCE_PATH),
    }


@st.cache_data(show_spinner=False)
def load_test_eval_v11() -> dict[str, np.ndarray]:
    """Load v1.1 test evaluation arrays (y_test, raw_probs, cal_probs)."""
    data = np.load(TEST_EVAL_V11_PATH)
    return {
        "y_test": data["y_test"],
        "raw_probs": data["raw_probs"],
        "cal_probs": data["cal_probs"],
    }


@st.cache_data(show_spinner=False)
def load_test_predictions() -> pd.DataFrame:
    """Load precomputed holdout test-set predictions and SHAP attributions."""
    return pd.read_parquet(TEST_PREDICTIONS_PATH)


@st.cache_data(show_spinner=False)
def load_model_benchmarks() -> dict[str, Any]:
    """Load precomputed model comparison metrics and ROC/PR curve coordinates."""
    with open(BENCHMARKS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)
