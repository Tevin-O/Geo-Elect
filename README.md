# Electoral Logistics, Data Veracity & Bottleneck Intelligence Platform

An institutional civic-analytics and machine learning decision-support web application built with **Streamlit**, **Plotly**, **GeoPandas**, **XGBoost**, **SHAP**, and **LIME**. The platform consumes Gold-layer electoral datasets and pre-serialized model artifacts to audit voter roll veracity, diagnose regional transfer pressures, calibrate bottleneck classification thresholds, and simulate polling-stream capacity interventions in real time.

---

## Architecture & Module Layout

```text
.
├── app.py                              # Streamlit entry point & global filter orchestration
├── requirements.txt                    # Pinned Python dependencies
├── scripts/
│   └── export_artifacts.py             # Offline training, CV benchmarking & joblib/parquet export
├── src/
│   ├── config.py                       # Relative paths, feature schemas, constants & palette
│   ├── data_loader.py                  # Cached Parquet/GeoJSON/artifact loaders & schema checks
│   ├── analytics.py                    # KPIs, constituency rollups, Kruskal-Wallis/Tukey HSD, tau metrics
│   ├── xai_engine.py                   # Global/local SHAP & LIME TabularExplainer engine
│   ├── simulator.py                    # "What-If" stream & transfer-pressure intervention simulator
│   └── components/
│       ├── styles.py                   # Light-first editorial CSS & tabular-numeral KPI cards
│       ├── overview.py                 # Tab 1: Executive Overview, Reconciliation & LaTeX Methodology
│       ├── veracity_audit.py           # Tab 2: Zero-Variance & High-Crowding Audit + CSV Export
│       ├── geospatial.py               # Tab 3: Choropleth Map, Rally Hubs & Regional ANOVA/Tukey
│       ├── calibration_lab.py          # Tab 4: ROC/PR Curves & Dynamic Threshold (tau) Lab
│       └── xai_simulator.py            # Tab 5: Global SHAP, Local SHAP+LIME & What-If Simulator
├── data/
│   ├── supervised_bottleneck_features.parquet
│   ├── kenya_electoral_intelligence_map.geojson
│   └── rally_500m_catchment_zones.geojson
└── models/                             # Pre-serialized runtime artifacts (zero-retrain startup)
    ├── scaler.joblib
    ├── xgb_bottleneck_tuned.joblib
    ├── shap_explainer.joblib
    ├── lime_reference.joblib
    ├── test_predictions.parquet
    └── model_benchmarks.json
```

---

## Empirical & Statistical Scope

- **National Footprint:** `27,187` registration centres, `45,931` polling streams, and `22,016,844` registered voters (2022 baseline) across `47` counties.
- **Target Definition:** Binary bottleneck risk $y_c = \mathbb{I}(\text{voters per stream}_c \ge 550)$, yielding `20,019` Normal Capacity (`73.63%`) and `7,168` Bottleneck Risk (`26.37%`) centres.
- **Macro Reconciliation:** Quantifies the variance between the Official IEBC Press Release (23 Apr 2026: `1,876,274` enrolments, `159,410` transfers) and the Enriched ELOG ECVR Snapshot (`2,345,476` enrolments, `243,630` transfers).
- **Forensic Veracity Audit:** Isolates `819` multi-stream centres (`3.01%`) exhibiting exact zero intra-centre stream variance ($\sigma_c^2 = 0.0$ for $S_c > 2$).
- **Regional Hypothesis Testing:** Evaluates regional transfer pressure using Shapiro-Wilk normality, Levene homoscedasticity, Kruskal-Wallis non-parametric ANOVA, and Tukey HSD post-hoc contrasts.
- **Zero-Leakage ML & XAI:** Trains and benchmarks Logistic Regression, Decision Trees (`max_depth=1, 6, None`), Random Forest, and Tuned XGBoost (`learning_rate=0.05, max_depth=4, n_estimators=150, subsample=0.8`) with precomputed test-set SHAP values and on-demand local SHAP + LIME explanations.

---

## Setup & Execution

### 1. Create Virtual Environment & Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Export Serialized Model & XAI Artifacts (if `models/` is not populated)
```bash
python scripts/export_artifacts.py
```

### 3. Launch the Application
```bash
streamlit run app.py
```

---

## Privacy, Security & Data Governance

- **Zero PII:** All datasets contain aggregated public polling centre, constituency, and county statistics.
- **No Hardcoded Credentials or Local Paths:** All file references use relative project paths (`data/...`, `models/...`), and geospatial basemaps use token-free `carto-positron` tiles.
