"""Tab 6: Privacy, Data Governance & Kenyan Legal Compliance."""

from __future__ import annotations

import streamlit as st


def render_governance_tab() -> None:
    """Render formal Kenyan legal compliance (KDPA 2019 & Constitution Art. 38 & 81)."""
    st.subheader("Privacy, Data Governance & Kenyan Legal Compliance")
    st.markdown(
        "This platform is engineered for transparent civic oversight while upholding strict statutory privacy "
        "and constitutional electoral-equity standards."
    )

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("#### Kenya Data Protection Act (KDPA, 2019)")
            st.markdown(
                "- **Data Minimization (Section 25):** Zero Personally Identifiable Information (PII)—no national ID "
                "numbers, biometric templates, phone numbers, or individual voter names—is ever ingested, processed, or stored.\n"
                "- **Purpose Limitation & Aggregation:** All machine learning features and forensic audits operate strictly on "
                "aggregated, publicly gazetted registration centre counts (`total_streams_2022`, `centre_total_voters_2022`) "
                "and county-level ECVR totals.\n"
                "- **Zero-Leakage & Reproducibility:** All model artifacts are pre-serialized locally (`models/`) without "
                "external API telemetry or user tracking."
            )

    with c2:
        with st.container(border=True):
            st.markdown("#### Constitution of Kenya (2010) — Articles 38 & 81")
            st.markdown(
                "- **Article 38 (Political Rights):** Guarantees every citizen the right to free, fair, and regular elections. "
                "Preventing 550+ voter/stream bottlenecks directly protects voters from de facto disenfranchisement caused by "
                "prohibitive election-day queue times.\n"
                "- **Article 81 (General Principles for the Electoral System):** Mandates fair administration and equal access "
                "to voting facilities. Our **ASAL vs. Urban/Agrarian Algorithmic Fairness Audit (Tab 4)** explicitly detects "
                "and mitigates spatial under-coverage in marginalized ASAL frontier counties."
            )

    st.markdown("---")
    with st.container(border=True):
        st.markdown("#### Public Data Sources & Attribution")
        st.markdown(
            "1. **IEBC 2022 Polling Station Register Baseline:** `27,187` registration centres, `45,931` streams, `22,016,844` registered voters.\n"
            "2. **IEBC Official ECVR Press Release (23 Apr 2026) & Enriched ELOG ECVR Snapshot:** `47` counties.\n"
            "3. **HDX Administrative Boundaries & OpenStreetMap (OSM):** County polygons and `1 km` nearby school proximity counts.\n\n"
            "**Authors:** Anonymous (Independent Civic Research Collective) — published strictly for public election preparedness and transparency."
        )
