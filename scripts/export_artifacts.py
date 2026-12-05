"""Offline training, v1.1 isotonic calibration, and artifact serialization pipeline.

Trains baseline classifiers, v1.0 Tuned XGBoost, and v1.1 Class-Weighted +
Isotonically Calibrated XGBoost (using FrozenEstimator on a 15% disjoint
calibration split), computes permutation importance and ASAL vs. Urban/Agrarian
fairness metrics, and serializes all artifacts to ``models/``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    ASAL_COUNTIES,
    BENCHMARKS_PATH,
    FEATURE_COLS,
    FEATURE_LABELS,
    LIME_REFERENCE_PATH,
    MODELS_DIR,
    PARQUET_PATH,
    RANDOM_STATE,
    SCALER_PATH,
    SHAP_EXPLAINER_PATH,
    SHAP_VALUES_TEST_PATH,
    TARGET_COL,
    TEST_EVAL_V11_PATH,
    TEST_PREDICTIONS_PATH,
    XGB_MODEL_PATH,
    XGB_V11_CALIBRATED_PATH,
    XGB_V11_WEIGHTED_PATH,
)


def export_all_artifacts() -> None:
    """Fit models, calibrate v1.1 probabilities, compute diagnostics & SHAP, and save artifacts."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading Gold Parquet dataset from {PARQUET_PATH} ...")
    df = pd.read_parquet(PARQUET_PATH)

    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].astype(int).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 1. Benchmark Suite (v1.0 comparison)
    models = {
        "Logistic Regression (Scaled)": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree (max_depth=1)": DecisionTreeClassifier(max_depth=1, random_state=RANDOM_STATE),
        "Decision Tree (max_depth=6)": DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE),
        "Decision Tree (max_depth=None)": DecisionTreeClassifier(max_depth=None, random_state=RANDOM_STATE),
        "Random Forest (150 trees, depth 10)": RandomForestClassifier(
            n_estimators=150, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Tuned XGBoost (v1.0)": XGBClassifier(
            learning_rate=0.05,
            max_depth=4,
            n_estimators=150,
            subsample=0.8,
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            n_jobs=-1,
        ),
    }

    benchmark_rows = []
    roc_curves = {}
    pr_curves = {}

    for name, clf in models.items():
        use_scaled = "Logistic" in name or "XGBoost" in name
        Xtr = X_train_scaled if use_scaled else X_train.values
        Xte = X_test_scaled if use_scaled else X_test.values

        clf.fit(Xtr, y_train)
        train_acc = float(accuracy_score(y_train, clf.predict(Xtr)))
        test_acc = float(accuracy_score(y_test, clf.predict(Xte)))
        y_prob = clf.predict_proba(Xte)[:, 1]
        test_auc = float(roc_auc_score(y_test, y_prob))

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        prec, rec, _ = precision_recall_curve(y_test, y_prob)

        idx_roc = np.linspace(0, len(fpr) - 1, min(150, len(fpr)), dtype=int)
        idx_pr = np.linspace(0, len(prec) - 1, min(150, len(prec)), dtype=int)

        roc_curves[name] = {
            "fpr": np.round(fpr[idx_roc], 5).tolist(),
            "tpr": np.round(tpr[idx_roc], 5).tolist(),
            "auc": round(test_auc, 4),
        }
        pr_curves[name] = {
            "recall": np.round(rec[idx_pr], 5).tolist(),
            "precision": np.round(prec[idx_pr], 5).tolist(),
        }

        benchmark_rows.append(
            {
                "Model": name,
                "Train Accuracy": round(train_acc, 4),
                "Test Accuracy": round(test_acc, 4),
                "Overfit Gap": round(train_acc - test_acc, 4),
                "Test ROC-AUC": round(test_auc, 4),
            }
        )

    xgb_v10 = models["Tuned XGBoost (v1.0)"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(xgb_v10, X_train_scaled, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
    cv_auc_mean = float(np.mean(cv_scores))

    # 2. v1.1 Upgrade: Class Imbalance Weighting + Isotonic Probability Calibration
    X_tr, X_cal, y_tr, y_cal = train_test_split(
        X_train_scaled, y_train, test_size=0.15, stratify=y_train, random_state=RANDOM_STATE
    )
    pos_weight = float((y_tr == 0).sum() / (y_tr == 1).sum())

    xgb_v11 = XGBClassifier(
        learning_rate=0.05,
        max_depth=4,
        n_estimators=150,
        subsample=0.8,
        scale_pos_weight=pos_weight,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    xgb_v11.fit(X_tr, y_tr)

    calibrated_xgb = CalibratedClassifierCV(
        FrozenEstimator(xgb_v11),
        method="isotonic",
    )
    calibrated_xgb.fit(X_cal, y_cal)

    raw_probs = xgb_v11.predict_proba(X_test_scaled)[:, 1]
    cal_probs = calibrated_xgb.predict_proba(X_test_scaled)[:, 1]

    raw_auc = float(roc_auc_score(y_test, raw_probs))
    cal_auc = float(roc_auc_score(y_test, cal_probs))
    raw_brier = float(brier_score_loss(y_test, raw_probs))
    cal_brier = float(brier_score_loss(y_test, cal_probs))

    print(f"Raw XGBoost v1.1 -> ROC-AUC: {raw_auc:.4f} | Brier Score: {raw_brier:.4f}")
    print(f"Calibrated v1.1  -> ROC-AUC: {cal_auc:.4f} | Brier Score: {cal_brier:.4f}")

    # Add Calibrated v1.1 curves
    fpr_c, tpr_c, _ = roc_curve(y_test, cal_probs)
    prec_c, rec_c, _ = precision_recall_curve(y_test, cal_probs)
    idx_roc_c = np.linspace(0, len(fpr_c) - 1, min(150, len(fpr_c)), dtype=int)
    idx_pr_c = np.linspace(0, len(prec_c) - 1, min(150, len(prec_c)), dtype=int)
    roc_curves["Calibrated XGBoost (v1.1)"] = {
        "fpr": np.round(fpr_c[idx_roc_c], 5).tolist(),
        "tpr": np.round(tpr_c[idx_roc_c], 5).tolist(),
        "auc": round(cal_auc, 4),
    }
    pr_curves["Calibrated XGBoost (v1.1)"] = {
        "recall": np.round(rec_c[idx_pr_c], 5).tolist(),
        "precision": np.round(prec_c[idx_pr_c], 5).tolist(),
    }

    # Threshold sweep
    threshold_rows = []
    for tau in np.arange(0.20, 0.55, 0.05):
        preds = (cal_probs >= tau).astype(int)
        prec, rec, f1, _ = precision_recall_fscore_support(y_test, preds, average="binary", zero_division=0)
        tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
        threshold_rows.append(
            {
                "threshold": round(float(tau), 2),
                "precision": round(float(prec), 3),
                "recall": round(float(rec), 3),
                "f1": round(float(f1), 3),
                "flagged_centres": int(tp + fp),
                "missed_bottlenecks": int(fn),
            }
        )

    # 3. Permutation Feature Importance (ROC-AUC Drop on Test Set)
    perm_res = permutation_importance(
        calibrated_xgb, X_test_scaled, y_test, scoring="roc_auc", n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1
    )
    perm_rows = []
    for i, col in enumerate(FEATURE_COLS):
        perm_rows.append(
            {
                "Feature": col,
                "Label": FEATURE_LABELS.get(col, col),
                "AUC_Drop_Mean": round(float(perm_res.importances_mean[i]), 4),
                "AUC_Drop_Std": round(float(perm_res.importances_std[i]), 4),
            }
        )
    perm_rows.sort(key=lambda r: r["AUC_Drop_Mean"], reverse=True)

    # 4. ASAL vs. Urban/Agrarian Algorithmic Fairness Audit
    test_meta = df.loc[X_test.index].copy()
    test_meta["y_true"] = y_test.values
    test_meta["v10_pred"] = (xgb_v10.predict_proba(X_test_scaled)[:, 1] >= 0.50).astype(int)
    test_meta["v11_cal_pred_025"] = (cal_probs >= 0.25).astype(int)
    test_meta["v11_cal_pred_020"] = (cal_probs >= 0.20).astype(int)
    county_norm = test_meta["county_name"].str.strip().str.upper()
    test_meta["Zone"] = np.where(county_norm.isin(ASAL_COUNTIES), "ASAL Frontier", "Urban / Agrarian")

    full_county_norm = df["county_name"].str.strip().str.upper()
    df_zone = np.where(full_county_norm.isin(ASAL_COUNTIES), "ASAL Frontier", "Urban / Agrarian")

    asal_audit_rows = []
    for zone_name in ["ASAL Frontier", "Urban / Agrarian"]:
        sub_full = df[df_zone == zone_name]
        sub_test = test_meta[test_meta["Zone"] == zone_name]
        osm_match_pct = float((sub_full["nearby_schools_1km"] > 0).mean() * 100)
        bottleneck_rate_pct = float(sub_full[TARGET_COL].mean() * 100)
        rec_v10 = float(recall_score(sub_test["y_true"], sub_test["v10_pred"], zero_division=0) * 100)
        rec_v11_025 = float(recall_score(sub_test["y_true"], sub_test["v11_cal_pred_025"], zero_division=0) * 100)
        rec_v11_020 = float(recall_score(sub_test["y_true"], sub_test["v11_cal_pred_020"], zero_division=0) * 100)
        asal_audit_rows.append(
            {
                "Zone": zone_name,
                "Total_Centres": int(len(sub_full)),
                "OSM_1km_Match_Pct": round(osm_match_pct, 1),
                "Bottleneck_Rate_Pct": round(bottleneck_rate_pct, 1),
                "Uncalibrated_v10_Recall_Pct": round(rec_v10, 1),
                "Calibrated_v11_Recall_025_Pct": round(rec_v11_025, 1),
                "Calibrated_v11_Recall_020_Pct": round(rec_v11_020, 1),
            }
        )

    # 5. SHAP TreeExplainer & Precomputed Test-Set SHAP Values (from xgb_v11)
    print("Computing SHAP TreeExplainer and test-set attributions...")
    explainer = shap.TreeExplainer(xgb_v11)
    shap_values_test = explainer.shap_values(X_test_scaled)
    if isinstance(shap_values_test, list):
        shap_values_test = shap_values_test[1]

    test_pred_df = X_test.copy()
    test_pred_df["y_true"] = y_test.values
    test_pred_df["y_prob"] = cal_probs
    test_pred_df["raw_prob"] = raw_probs
    test_pred_df["orig_index"] = X_test.index
    for idx_col, col_name in enumerate(FEATURE_COLS):
        test_pred_df[f"shap_{col_name}"] = shap_values_test[:, idx_col]

    # 6. Persist All Artifacts
    joblib.dump(scaler, SCALER_PATH, compress=3)
    joblib.dump(xgb_v10, XGB_MODEL_PATH, compress=3)
    joblib.dump(xgb_v11, XGB_V11_WEIGHTED_PATH, compress=3)
    joblib.dump(calibrated_xgb, XGB_V11_CALIBRATED_PATH, compress=3)
    joblib.dump(explainer, SHAP_EXPLAINER_PATH, compress=3)
    np.save(SHAP_VALUES_TEST_PATH, shap_values_test)
    np.savez(
        TEST_EVAL_V11_PATH,
        y_test=y_test.to_numpy(),
        raw_probs=raw_probs,
        cal_probs=cal_probs,
    )

    rng = np.random.default_rng(RANDOM_STATE)
    ref_idx = rng.choice(len(X_train_scaled), size=min(2000, len(X_train_scaled)), replace=False)
    joblib.dump(
        {
            "X_train_scaled_sample": X_train_scaled[ref_idx],
            "X_train_raw_sample": X_train.iloc[ref_idx].values,
            "feature_names": FEATURE_COLS,
            "class_names": ["Normal Capacity", "Bottleneck Risk"],
        },
        LIME_REFERENCE_PATH,
        compress=3,
    )

    test_pred_df.to_parquet(TEST_PREDICTIONS_PATH, index=False)

    benchmarks_payload = {
        "table": benchmark_rows,
        "roc_curves": roc_curves,
        "pr_curves": pr_curves,
        "xgb_cv_roc_auc": round(cv_auc_mean, 4),
        "v11_metrics": {
            "pos_weight": round(pos_weight, 2),
            "raw_auc": round(raw_auc, 4),
            "cal_auc": round(cal_auc, 4),
            "raw_brier": round(raw_brier, 4),
            "cal_brier": round(cal_brier, 4),
            "brier_reduction_pct": round((raw_brier - cal_brier) / raw_brier * 100, 1),
        },
        "threshold_sweep": threshold_rows,
        "permutation_importance": perm_rows,
        "asal_audit": asal_audit_rows,
        "test_size": int(len(y_test)),
        "test_positives": int(y_test.sum()),
        "test_negatives": int((y_test == 0).sum()),
        "shap_base_value": float(np.atleast_1d(explainer.expected_value)[-1]),
    }
    with open(BENCHMARKS_PATH, "w", encoding="utf-8") as f:
        json.dump(benchmarks_payload, f, indent=2)

    print(f"All v1.1 artifacts successfully exported to {MODELS_DIR}/")


if __name__ == "__main__":
    export_all_artifacts()
