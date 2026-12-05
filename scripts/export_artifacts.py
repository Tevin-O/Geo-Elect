"""Offline training and artifact serialization pipeline.

Trains the baseline classifiers and tuned XGBoost model on the zero-leakage
Gold Parquet dataset, computes 5-fold CV ROC-AUC, precomputes test-set
predictions and SHAP values, and serializes all artifacts to ``models/``
so the runtime web application loads in milliseconds with zero retraining.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

# Ensure project root is on sys.path when executed as a standalone script
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    BENCHMARKS_PATH,
    FEATURE_COLS,
    LIME_REFERENCE_PATH,
    MODELS_DIR,
    PARQUET_PATH,
    RANDOM_STATE,
    SCALER_PATH,
    SHAP_EXPLAINER_PATH,
    TARGET_COL,
    TEST_PREDICTIONS_PATH,
    XGB_MODEL_PATH,
)


def export_all_artifacts() -> None:
    """Fit models, compute diagnostics & SHAP values, and save artifacts."""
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

    # 1. Benchmark Suite
    models = {
        "Logistic Regression (Scaled)": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree (max_depth=1)": DecisionTreeClassifier(max_depth=1, random_state=RANDOM_STATE),
        "Decision Tree (max_depth=6)": DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE),
        "Decision Tree (max_depth=None)": DecisionTreeClassifier(max_depth=None, random_state=RANDOM_STATE),
        "Random Forest (150 trees, depth 10)": RandomForestClassifier(
            n_estimators=150, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Tuned XGBoost": XGBClassifier(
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

        # Downsample curve points cleanly for lightweight JSON serialization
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
        print(f"  {name:<36} | Train={train_acc:.4f} | Test={test_acc:.4f} | AUC={test_auc:.4f}")

    # 5-Fold Stratified CV ROC-AUC for Tuned XGBoost
    xgb_model = models["Tuned XGBoost"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(xgb_model, X_train_scaled, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
    cv_auc_mean = float(np.mean(cv_scores))
    print(f"  Tuned XGBoost 5-Fold CV ROC-AUC: {cv_auc_mean:.4f}")

    # 2. SHAP TreeExplainer & Precomputed Test-Set SHAP Values
    print("Computing SHAP TreeExplainer and test-set attributions...")
    explainer = shap.TreeExplainer(xgb_model)
    shap_values_test = explainer.shap_values(X_test_scaled)
    if isinstance(shap_values_test, list):
        shap_values_test = shap_values_test[1]

    # 3. Save Test Predictions & SHAP values for instant zero-retrain dashboard loading
    y_test_prob = xgb_model.predict_proba(X_test_scaled)[:, 1]
    test_pred_df = X_test.copy()
    test_pred_df["y_true"] = y_test.values
    test_pred_df["y_prob"] = y_test_prob
    test_pred_df["orig_index"] = X_test.index
    for idx_col, col_name in enumerate(FEATURE_COLS):
        test_pred_df[f"shap_{col_name}"] = shap_values_test[:, idx_col]

    # 4. Persist Artifacts
    joblib.dump(scaler, SCALER_PATH, compress=3)
    joblib.dump(xgb_model, XGB_MODEL_PATH, compress=3)
    joblib.dump(explainer, SHAP_EXPLAINER_PATH, compress=3)

    # Store compact scaled training reference (2,000 stratified samples) for LIME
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
        "test_size": int(len(y_test)),
        "test_positives": int(y_test.sum()),
        "test_negatives": int((y_test == 0).sum()),
        "shap_base_value": float(np.atleast_1d(explainer.expected_value)[-1]),
    }
    with open(BENCHMARKS_PATH, "w", encoding="utf-8") as f:
        json.dump(benchmarks_payload, f, indent=2)

    print(f"All artifacts successfully exported to {MODELS_DIR}/")


if __name__ == "__main__":
    export_all_artifacts()
