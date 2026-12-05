# Kenya Electoral Logistics, Data Veracity & August 2027 Readiness Platform

An institutional civic-analytics and machine learning decision-support web application built with **Streamlit**, **Plotly**, **GeoPandas**, **XGBoost (v1.1)**, **SHAP**, and **LIME**. Designed for both technical evaluators and the general public, the platform audits voter roll integrity, maps inter-county transfer pressures, calibrates bottleneck detection thresholds, and simulates polling-stream capacity interventions ahead of the August 2027 General Election.

---

## Architecture & Module Layout

```text
.
├── app.py                              # Streamlit entry point, welcome guide & global filters
├── requirements.txt                    # Pinned Python dependencies
├── scripts/
│   └── export_artifacts.py             # Offline v1.1 training, isotonic calibration & export
├── src/
│   ├── config.py                       # Relative paths, feature schemas, ASAL zones & palette
│   ├── data_loader.py                  # Cached Parquet/GeoJSON/v1.1 artifact loaders
│   ├── analytics.py                    # KPIs, constituency rollups, Kruskal-Wallis/Tukey HSD
│   ├── xai_engine.py                   # Global/local SHAP & LIME TabularExplainer engine
│   ├── simulator.py                    # "What-If" stream & transfer-pressure simulator
│   └── components/
│       ├── styles.py                   # Spacious light-first editorial CSS & KPI cards
│       ├── overview.py                 # Tab 1: National Overview, Reconciliation & Forensic Audit
│       ├── geospatial.py               # Tab 2: ECVR Sunburst, Choropleth Map & Regional ANOVA
│       ├── xai_simulator.py            # Tab 3: County Search, Action Brief CSV, SHAP+LIME & Simulator
│       ├── calibration_lab.py          # Tab 4: v1.1 Calibration, Presets & ASAL Fairness Audit
│       ├── future_roadmap.py           # Tab 5: August 2027 Case Study & v2.0 Research Roadmap
│       └── governance.py               # Tab 6: KDPA (2019) & Constitution Art. 38/81 Compliance
├── data/
│   ├── supervised_bottleneck_features.parquet
│   ├── kenya_electoral_intelligence_map.geojson
│   └── rally_500m_catchment_zones.geojson
└── models/                             # Pre-serialized v1.0 & v1.1 runtime artifacts
    ├── scaler.joblib
    ├── xgb_bottleneck_tuned.joblib
    ├── xgb_v11_weighted.joblib
    ├── xgb_v11_calibrated.joblib
    ├── shap_explainer.joblib
    ├── shap_values_test.npy
    ├── lime_reference.joblib
    ├── test_eval_v11.npz
    ├── test_predictions.parquet
    └── model_benchmarks.json
```

---

## Key Analytical & ML Upgrades (v1.1)

- **Class-Imbalance Weighting (`scale_pos_weight = 2.79`):** Rebalances the `73.63%` Normal vs. `26.37%` Bottleneck split so XGBoost actively learns minority overcrowding patterns.
- **Isotonic Probability Calibration (`FrozenEstimator`):** Calibrates weighted XGBoost scores on a disjoint 15% calibration split, reducing Brier Score from **`0.1987` to `0.1600`** (`-19.5%` probability error) while preserving ROC-AUC (`0.7293`).
- **Operational Threshold Presets:** Exposes one-click presets for **F1-Optimal (`tau = 0.25`)**, **Balanced (`tau = 0.30`)**, and **Tier-1 Emergency Audit (`tau = 0.45`)**.
- **Algorithmic Equity Audit (ASAL vs. Urban/Agrarian):** Quantifies OpenStreetMap infrastructure sparsity in ASAL frontier counties and demonstrates how lower regional thresholds mitigate under-detection in marginalized areas.
- **Forensic Veracity & ECVR Reconciliation:** Flags `819` multi-stream centres (`3.01%`) with zero intra-centre stream variance ($\sigma_c^2 = 0.0$) and reconciles the IEBC (23 Apr 2026) vs. ELOG ECVR snapshots.

---

## Setup & Execution

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Export v1.1 calibrated model & XAI artifacts (if models/ is missing)
python scripts/export_artifacts.py

# Launch the 6-tab dashboard
streamlit run app.py
```

---

## Privacy, Security & Legal Compliance

- **Kenya Data Protection Act (KDPA, 2019):** Zero PII processed; all analytics operate strictly on aggregated public polling centre and ECVR totals.
- **Constitution of Kenya (2010), Articles 38 & 81:** Advances equal access to polling facilities and spatial fairness across all 47 counties.
- **Token-Free Geospatial Rendering:** Uses relative project paths and `carto-positron` basemaps with no hardcoded credentials.
