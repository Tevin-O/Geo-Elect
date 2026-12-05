"""Central configuration, constants, feature schemas, and editorial theme palette."""

from pathlib import Path

# Relative project paths (never hardcode user home directories)
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"

PARQUET_PATH = DATA_DIR / "supervised_bottleneck_features.parquet"
COUNTY_GEOJSON_PATH = DATA_DIR / "kenya_electoral_intelligence_map.geojson"
RALLY_GEOJSON_PATH = DATA_DIR / "rally_500m_catchment_zones.geojson"

# Serialized model artifact paths (v1.0 & v1.1)
SCALER_PATH = MODELS_DIR / "scaler.joblib"
XGB_MODEL_PATH = MODELS_DIR / "xgb_bottleneck_tuned.joblib"
XGB_V11_WEIGHTED_PATH = MODELS_DIR / "xgb_v11_weighted.joblib"
XGB_V11_CALIBRATED_PATH = MODELS_DIR / "xgb_v11_calibrated.joblib"
SHAP_EXPLAINER_PATH = MODELS_DIR / "shap_explainer.joblib"
SHAP_VALUES_TEST_PATH = MODELS_DIR / "shap_values_test.npy"
LIME_REFERENCE_PATH = MODELS_DIR / "lime_reference.joblib"
TEST_EVAL_V11_PATH = MODELS_DIR / "test_eval_v11.npz"
TEST_PREDICTIONS_PATH = MODELS_DIR / "test_predictions.parquet"
BENCHMARKS_PATH = MODELS_DIR / "model_benchmarks.json"

# Zero-leakage supervised ML feature columns
FEATURE_COLS = [
    "total_streams_2022",
    "ward_centre_count",
    "nearby_schools_1km",
    "Enrolments",
    "Transfers",
    "Efficiency",
    "Transfer_Pressure",
]

FEATURE_LABELS = {
    "total_streams_2022": "Allocated Polling Streams (2022)",
    "ward_centre_count": "Ward Registration Centres",
    "nearby_schools_1km": "Nearby Schools (1km Radius)",
    "Enrolments": "County New Enrolments (ECVR)",
    "Transfers": "County Inter-County Transfers",
    "Efficiency": "County ECVR Efficiency (%)",
    "Transfer_Pressure": "County Transfer Pressure (%)",
}

TARGET_COL = "Bottleneck_Risk"
BOTTLENECK_STREAM_THRESHOLD = 550
IEBC_STATUTORY_CAP = 700
RANDOM_STATE = 42

# ASAL Frontier Counties (Kenya Equalization Fund / Arid & Semi-Arid classification)
ASAL_COUNTIES = {
    "TURKANA",
    "MARSABIT",
    "MANDERA",
    "WAJIR",
    "GARISSA",
    "TANA RIVER",
    "ISIOLO",
    "SAMBURU",
    "WEST POKOT",
    "BARINGO",
    "LAIKIPIA",
    "NAROK",
    "KAJIADO",
    "KWALE",
    "KILIFI",
    "LAMU",
    "TAITA TAVETA",
    "KITUI",
    "MAKUENI",
    "THARAKA NITHI",
    "EMBU",
    "NYERI",
}

# Verified macro reconciliation constants (IEBC Press Release 23 Apr 2026 vs Enriched ELOG ECVR)
MACRO_RECONCILIATION = {
    "iebc_counties": 47,
    "iebc_enrolments": 1_876_274,
    "iebc_transfers": 159_410,
    "elog_counties": 47,
    "elog_enrolments": 2_345_476,
    "elog_transfers": 243_630,
    "delta_enrolments": 469_202,
    "delta_enrolments_pct": 25.01,
    "delta_transfers": 84_220,
    "delta_transfers_pct": 52.83,
}

# Institutional civic-analytics palette (light-first, high-contrast, no neon)
PALETTE = {
    "navy": "#1B365D",
    "slate": "#334155",
    "muted_slate": "#64748B",
    "border": "#CBD5E1",
    "surface": "#F8FAFC",
    "white": "#FFFFFF",
    "amber": "#B45309",
    "amber_light": "#FEF3C7",
    "crimson": "#991B1B",
    "crimson_light": "#FEE2E2",
    "teal": "#0F766E",
    "teal_light": "#CCFBF1",
    "blue_accent": "#1D4ED8",
}
