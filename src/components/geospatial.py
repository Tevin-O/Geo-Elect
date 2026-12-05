"""Tab 3: Geospatial & Regional Transfer Pressure Analytics."""

from __future__ import annotations

from typing import Any

import geopandas as gpd
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.analytics import (
    build_constituency_summary,
    compute_regional_hypothesis_tests,
    enrich_county_metrics,
)
from src.config import PALETTE


def render_geospatial_tab(
    df_filtered: pd.DataFrame,
    gdf_counties: gpd.GeoDataFrame,
    geojson_dict: dict[str, Any],
    gdf_rally: gpd.GeoDataFrame,
) -> None:
    """Render county choropleth map, constituency rollup, and regional Kruskal-Wallis/Tukey tests."""
    st.subheader("Geospatial & Regional Transfer Pressure Analytics")

    selected_regions = df_filtered["Region"].unique().tolist()
    selected_counties = df_filtered["county_key"].unique().tolist()

    gdf_enriched = enrich_county_metrics(gdf_counties, df_filtered)
    gdf_view = gdf_enriched[
        gdf_enriched["Region"].isin(selected_regions) & gdf_enriched["county_key"].isin(selected_counties)
    ].copy()

    c_ctrl1, c_ctrl2 = st.columns([2, 1])
    with c_ctrl1:
        map_metric = st.radio(
            "Choropleth Metric",
            options=["Transfer_Pressure", "Bottleneck_Risk_Rate", "Avg_Voters_Per_Stream"],
            format_func=lambda m: {
                "Transfer_Pressure": "Transfer Pressure (%)",
                "Bottleneck_Risk_Rate": "Bottleneck Risk Rate (%)",
                "Avg_Voters_Per_Stream": "Average Voters / Stream",
            }[m],
            horizontal=True,
        )
    with c_ctrl2:
        show_rally = st.checkbox("Overlay 500m Rally Catchment Hubs", value=True)

    if len(gdf_view) > 0:
        fig_map = px.choropleth_map(
            gdf_view,
            geojson=geojson_dict,
            locations=gdf_view.index,
            color=map_metric,
            hover_name="County",
            hover_data=["Region", "Enrolments", "Transfers", "Transfer_Pressure", "Bottleneck_Risk_Rate"],
            color_continuous_scale="YlOrRd",
            map_style="carto-positron",
            zoom=5.1,
            center={"lat": 0.25, "lon": 37.9},
            opacity=0.78,
            height=500,
        )
        if show_rally and len(gdf_rally) > 0:
            rally_view = gdf_rally[gdf_rally["county_key"].isin(selected_counties)]
            if len(rally_view) > 0:
                fig_map.add_trace(
                    go.Scattermap(
                        lat=rally_view["lat"],
                        lon=rally_view["lon"],
                        mode="markers",
                        marker=dict(size=8, color=PALETTE["navy"], opacity=0.9),
                        text=rally_view["clean_name"]
                        + " ("
                        + rally_view["centre_total_voters_2022"].astype(str)
                        + " voters)",
                        hoverinfo="text",
                        name="500m Rally Hubs",
                    )
                )
        fig_map.update_layout(margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig_map, use_container_width=True)
    else:
        st.info("No county polygons match the active global filters.")

    st.markdown("---")
    st.markdown("#### Regional Transfer Pressure Diagnostics (Kruskal-Wallis & Tukey HSD)")
    reg_tests = compute_regional_hypothesis_tests(gdf_counties)
    shapiro_w, shapiro_p = reg_tests["shapiro"]
    levene_w, levene_p = reg_tests["levene"]
    kw_h, kw_p = reg_tests["kruskal"]

    st.info(
        f"**Normality (Shapiro-Wilk):** W = {shapiro_w:.4f}, p = {shapiro_p:.4f} (non-normal, right-skewed)  |  "
        f"**Homoscedasticity (Levene):** W = {levene_w:.4f}, p = {levene_p:.4f}  |  "
        f"**Kruskal-Wallis:** H = {kw_h:.4f}, p = {kw_p:.4f} (statistically significant regional effect)"
    )

    col_box, col_tbl = st.columns([1.15, 1.0])
    with col_box:
        fig_box = px.box(
            gdf_counties[gdf_counties["Region"].isin(selected_regions)],
            x="Region",
            y="Transfer_Pressure",
            color="Region",
            points="all",
            hover_name="County",
            template="plotly_white",
            title="Regional Transfer Pressure Distribution (%)",
            height=400,
        )
        fig_box.update_layout(showlegend=False, xaxis_tickangle=-30, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_box, use_container_width=True)

    with col_tbl:
        st.markdown("**Regional Summary Table**")
        st.dataframe(reg_tests["regional_table"], use_container_width=True, hide_index=True)

        st.markdown("**Tukey HSD Significant Pairwise Contrasts (p-adj < 0.05)**")
        tukey_sig = reg_tests["tukey_df"][reg_tests["tukey_df"]["p-adj"] < 0.05]
        st.dataframe(tukey_sig, use_container_width=True, hide_index=True)

    with st.expander("Constituency-Level Bottleneck Aggregation (Admin-2)", expanded=False):
        const_df = build_constituency_summary(df_filtered)
        st.dataframe(const_df, use_container_width=True, hide_index=True)
