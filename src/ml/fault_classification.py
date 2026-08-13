# =============================================================================
# src/ml/fault_classification.py
#
# TRACK B supervised fault classification demonstration (Sections 40-42).
# Compares Logistic Regression, Random Forest, XGBoost and SVM using
# GROUPED cross-validation (Group_ID = virtual asset) so that sessions from
# the same virtual asset never appear in both train and test (Section 36 --
# data leakage prevention is treated as critical here).
#
# Results describe TRACK B (synthetic fault-bank) performance only and must
# never be presented as IMFA plant performance (Section 4).
# =============================================================================
from __future__ import annotations
import os
import sys
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import (balanced_accuracy_score, precision_recall_fscore_support,
                              confusion_matrix, classification_report)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.utilities.config import PROJECT_ROOT

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False

MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "supervised")
os.makedirs(MODEL_DIR, exist_ok=True)

LEAKAGE_COLUMNS = {"Simulated_Severity"}
NON_PREDICTOR_HINTS = ("Data_Quality", "Group_ID", "Dataset_Tag")


def select_feature_columns(df: pd.DataFrame) -> list[str]:
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    cols = [c for c in numeric if c not in LEAKAGE_COLUMNS
            and not any(h in c for h in NON_PREDICTOR_HINTS)]
    # Ambient_Temperature_C (and anything else) that is entirely NaN carries
    # no information and only triggers imputer warnings -- e.g. Ambient
    # temperature is UNKNOWN / TO BE MEASURED, not part of the real data
    # contract, and was never populated.
    cols = [c for c in cols if not df[c].isna().all()]
    return cols


def build_models() -> dict:
    models = {
        "LogisticRegression": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000)),
        ]),
        "RandomForest": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(n_estimators=300, max_depth=None,
                                            random_state=42, class_weight="balanced_subsample")),
        ]),
        "SVM_RBF": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("clf", SVC(kernel="rbf", class_weight="balanced")),
        ]),
    }
    if HAS_XGB:
        models["XGBoost"] = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("clf", XGBClassifier(n_estimators=250, max_depth=4, learning_rate=0.08,
                                   subsample=0.9, colsample_bytree=0.8,
                                   eval_metric="mlogloss", random_state=42)),
        ])
    return models


def run_fault_classification(df: pd.DataFrame, n_splits: int = 5) -> dict:
    feature_cols = select_feature_columns(df)
    # NOTE: pandas 3.x defaults some columns to PyArrow-backed extension
    # arrays, which sklearn's fancy-indexing does not support cleanly.
    # Force plain numpy arrays before handing anything to sklearn.
    X = df[feature_cols].to_numpy(dtype=np.float64)
    y = df["Fault_Type"].astype(str).to_numpy(dtype=object)
    groups = df["Group_ID"].astype(str).to_numpy(dtype=object)

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    models = build_models()
    le = LabelEncoder().fit(y)
    y_encoded = le.transform(y)

    results = {}
    predictions = {}
    for name, pipe in models.items():
        # XGBoost's sklearn wrapper requires integer-encoded class labels
        # (0..n_classes-1); every other model here is fine with the
        # original string Fault_Type labels.
        if name == "XGBoost":
            y_pred_enc = cross_val_predict(pipe, X, y_encoded, cv=sgkf, groups=groups, n_jobs=1)
            y_pred = le.inverse_transform(y_pred_enc)
        else:
            y_pred = cross_val_predict(pipe, X, y, cv=sgkf, groups=groups, n_jobs=1)
        bal_acc = balanced_accuracy_score(y, y_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(y, y_pred, average="macro", zero_division=0)
        results[name] = {
            "balanced_accuracy": float(bal_acc),
            "precision_macro": float(prec),
            "recall_macro": float(rec),
            "f1_macro": float(f1),
        }
        predictions[name] = y_pred
        print(f"  {name:20s} balanced_acc={bal_acc:.3f} f1_macro={f1:.3f}")

    best_name = max(results, key=lambda k: results[k]["balanced_accuracy"])
    best_pred = predictions[best_name]
    labels_sorted = sorted(np.unique(y))
    cm = confusion_matrix(y, best_pred, labels=labels_sorted)
    report_txt = classification_report(y, best_pred, labels=labels_sorted, zero_division=0)

    # Fit the best model on ALL data for the registry / explainability
    best_pipe = build_models()[best_name]
    if best_name == "XGBoost":
        best_pipe.fit(X, y_encoded)
    else:
        best_pipe.fit(X, y)
    model_path = os.path.join(MODEL_DIR, f"track_b_{best_name.lower()}.joblib")
    joblib.dump({"pipeline": best_pipe, "feature_columns": feature_cols, "classes": labels_sorted,
                 "label_encoder": le if best_name == "XGBoost" else None}, model_path)

    feature_importance = None
    clf = best_pipe.named_steps.get("clf")
    if hasattr(clf, "feature_importances_"):
        fi = pd.Series(clf.feature_importances_, index=feature_cols).sort_values(ascending=False)
        feature_importance = fi.head(20)

    return {
        "feature_columns": feature_cols,
        "n_samples": len(df),
        "n_classes": len(labels_sorted),
        "classes": labels_sorted,
        "model_comparison": results,
        "best_model": best_name,
        "confusion_matrix": cm,
        "y_true": y,
        "y_pred_best": best_pred,
        "classification_report_text": report_txt,
        "model_path": os.path.relpath(model_path, PROJECT_ROOT),
        "feature_importance_top20": feature_importance,
        "has_xgboost": HAS_XGB,
    }


if __name__ == "__main__":
    df = pd.read_csv(os.path.join(PROJECT_ROOT, "data", "features", "fault_bank_features.csv"))
    out = run_fault_classification(df)
    print("\nBest model:", out["best_model"])
    print(out["classification_report_text"])
    if out["feature_importance_top20"] is not None:
        print("\nTop features:\n", out["feature_importance_top20"])
