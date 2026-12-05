"""Statistical diagnostics, regional hypothesis testing, and threshold calibration."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from statsmodels.stats.multicomp import pairwise_tukeyhsd


def compute_filtered_kpis(df_centres: pd.DataFrame) -> dict[str, str | int | float]:
    """Compute summary KPIs for the currently filtered registration centres."""
    n_centres = len(df_centres)
    total_streams = int(df_centres["total_streams_2022"].sum()) if n_centres else 0
    total_voters = int(df_centres["centre_total_voters_2022"].sum()) if n_centres else 0
    high_risk = int(df_centres["Bottleneck_Risk"].sum()) if n_centres else 0
    zero_var = int(df_centres["is_zero_var_anomaly"].sum()) if n_centres else 0

    risk_pct = (high_risk / n_centres * 100) if n_centres else 0.0
    zero_var_pct = (zero_var / n_centres * 100) if n_centres else 0.0

    return {
        "n_centres": n_centres,
        "total_streams": total_streams,
        "total_voters_m": total_voters / 1_000_000,
        "total_voters": total_voters,
        "high_risk": high_risk,
        "risk_pct": risk_pct,
        "zero_var": zero_var,
        "zero_var_pct": zero_var_pct,
    }


def build_constituency_summary(df_centres: pd.DataFrame) -> pd.DataFrame:
    """Aggregate registration centre metrics to Admin-2 constituency level."""
    agg = (
        df_centres.groupby(["Region", "county_name", "constituency_code"], as_index=False)
        .agg(
            Centres=("reg_centre_code", "count"),
            Streams=("total_streams_2022", "sum"),
            Voters=("centre_total_voters_2022", "sum"),
            Bottleneck_Centres=("Bottleneck_Risk", "sum"),
            Zero_Var_Anomalies=("is_zero_var_anomaly", "sum"),
            Avg_Voters_Per_Stream=("avg_voters_per_stream", "mean"),
            Transfer_Pressure=("Transfer_Pressure", "mean"),
        )
    )
    agg["Bottleneck_Rate_Pct"] = (agg["Bottleneck_Centres"] / agg["Centres"] * 100).round(2)
    agg["Avg_Voters_Per_Stream"] = agg["Avg_Voters_Per_Stream"].round(1)
    agg["Transfer_Pressure"] = agg["Transfer_Pressure"].round(2)
    return agg.sort_values("Bottleneck_Rate_Pct", ascending=False)


def enrich_county_metrics(gdf_counties: pd.DataFrame, df_centres: pd.DataFrame) -> pd.DataFrame:
    """Merge centre-level bottleneck rates onto county GeoDataFrame for choropleth mapping."""
    county_agg = (
        df_centres.groupby("county_key", as_index=False)
        .agg(
            Centres=("reg_centre_code", "count"),
            Bottleneck_Centres=("Bottleneck_Risk", "sum"),
            Avg_Voters_Per_Stream=("avg_voters_per_stream", "mean"),
            Zero_Var_Anomalies=("is_zero_var_anomaly", "sum"),
        )
    )
    county_agg["Bottleneck_Risk_Rate"] = (
        county_agg["Bottleneck_Centres"] / county_agg["Centres"] * 100
    ).round(2)
    county_agg["Avg_Voters_Per_Stream"] = county_agg["Avg_Voters_Per_Stream"].round(1)

    merged = gdf_counties.copy()
    merged["__orig_idx"] = merged.index
    merged = merged.merge(county_agg, on="county_key", how="left").set_index("__orig_idx")
    return merged


def compute_regional_hypothesis_tests(gdf_counties: pd.DataFrame) -> dict[str, object]:
    """Compute Shapiro-Wilk, Levene, Kruskal-Wallis, regional table, and Tukey HSD."""
    df = gdf_counties[["County", "Region", "Enrolments", "Transfers", "Transfer_Pressure"]].dropna().copy()

    # Regional summary table
    reg_summary = (
        df.groupby("Region", as_index=False)
        .agg(
            Counties=("County", "count"),
            Total_Transfers=("Transfers", "sum"),
            Mean_Pressure_Pct=("Transfer_Pressure", "mean"),
            Median_Pressure_Pct=("Transfer_Pressure", "median"),
        )
        .sort_values("Mean_Pressure_Pct", ascending=False)
    )
    reg_summary["Mean_Pressure_Pct"] = reg_summary["Mean_Pressure_Pct"].round(2)
    reg_summary["Median_Pressure_Pct"] = reg_summary["Median_Pressure_Pct"].round(2)

    # Hypothesis tests
    shapiro_stat, shapiro_p = stats.shapiro(df["Transfer_Pressure"])
    groups = [grp["Transfer_Pressure"].values for _, grp in df.groupby("Region") if len(grp) > 0]
    levene_stat, levene_p = stats.levene(*groups)
    kruskal_h, kruskal_p = stats.kruskal(*groups)

    # Tukey HSD post-hoc
    tukey = pairwise_tukeyhsd(endog=df["Transfer_Pressure"], groups=df["Region"], alpha=0.05)
    tukey_df = pd.DataFrame(data=tukey._results_table.data[1:], columns=tukey._results_table.data[0])
    tukey_df["meandiff"] = pd.to_numeric(tukey_df["meandiff"]).round(4)
    tukey_df["p-adj"] = pd.to_numeric(tukey_df["p-adj"]).round(4)
    tukey_df = tukey_df.sort_values("p-adj")

    return {
        "regional_table": reg_summary,
        "shapiro": (round(float(shapiro_stat), 4), round(float(shapiro_p), 4)),
        "levene": (round(float(levene_stat), 4), round(float(levene_p), 4)),
        "kruskal": (round(float(kruskal_h), 4), round(float(kruskal_p), 4)),
        "tukey_df": tukey_df,
    }


def compute_threshold_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, float | int]:
    """Compute Confusion Matrix and classification metrics at probability cutoff tau."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "flagged_pct": float(y_pred.mean() * 100),
    }
