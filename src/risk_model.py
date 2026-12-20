"""Module 1 (Part B): Leakage-Free ML Risk Classifier & Evaluation (FR-1.3 to FR-1.7)."""

import json
import os
import sys
from pathlib import Path
from typing import Dict, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.data_pipeline import (
    CATEGORICAL_COL,
    NUMERIC_COLS,
    TARGET_COL,
    load_and_clean_patient_data,
)

PRIOR_HISTORY_MAP = {"None": 0, "Mild": 1, "Moderate": 2}
FEATURE_COLS = NUMERIC_COLS + [CATEGORICAL_COL, "Pre_Existing_Conditions"]


def prepare_and_split(
    df: pd.DataFrame, random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, StandardScaler]:
    """FR-1.3 & FR-1.4: Stratified 80/20 split FIRST, then fit StandardScaler on train only."""
    work_df = df.copy()
    work_df[CATEGORICAL_COL] = work_df[CATEGORICAL_COL].map(PRIOR_HISTORY_MAP).astype(int)

    X = work_df[FEATURE_COLS].copy()
    y = work_df[TARGET_COL].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state, stratify=y
    )

    # Fit StandardScaler strictly on training data (zero data leakage)
    scaler = StandardScaler()
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[NUMERIC_COLS] = scaler.fit_transform(X_train[NUMERIC_COLS])
    X_test[NUMERIC_COLS] = scaler.transform(X_test[NUMERIC_COLS])

    # Verify FR-1.3 post-scaling mean ~ 0 and std ~ 1 on training set
    for col in NUMERIC_COLS:
        assert abs(X_train[col].mean()) < 1e-6, f"{col} train mean not ~0"
        assert abs(X_train[col].std(ddof=0) - 1.0) < 1e-6, f"{col} train std not ~1"

    return X_train, X_test, y_train, y_test, scaler


def plot_confusion_matrices(cm_dict: Dict[str, np.ndarray], save_path: Path) -> None:
    """Save side-by-side confusion matrices for both models."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    labels = ["Low Risk (0)", "High Risk (1)"]
    for ax, (name, cm) in zip(axes, cm_dict.items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
            ax=ax,
        )
        ax.set_title(f"{name.replace('_', ' ').title()} Confusion Matrix")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def train_and_evaluate(
    raw_path: str = "data/patient_records.csv",
    clean_out_path: str = "data/patient_records_clean.csv",
    outputs_dir: str = "outputs",
) -> dict:
    """Train Logistic Regression & Random Forest, evaluate, and serialize best model."""
    out_dir = Path(outputs_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    clean_df, clean_audit = load_and_clean_patient_data(raw_path, clean_out_path)
    X_train, X_test, y_train, y_test, scaler = prepare_and_split(clean_df, random_state=42)

    # FR-1.5: Train both Logistic Regression and Random Forest on identical training data
    candidates = {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
        "random_forest": RandomForestClassifier(
            n_estimators=200, max_depth=6, min_samples_leaf=4, random_state=42
        ),
    }

    metrics_summary = {}
    cm_dict = {}
    report_lines = ["# Module 1 — Clinical Risk Classifier Evaluation Report\n"]

    best_name = None
    best_f1 = -1.0
    best_model = None
    best_probs = None

    for name, model in candidates.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]

        f1 = float(f1_score(y_test, preds))
        prec = float(precision_score(y_test, preds))
        rec = float(recall_score(y_test, preds))
        auc_score = float(roc_auc_score(y_test, probs))
        cm = confusion_matrix(y_test, preds)
        cls_rep = classification_report(y_test, preds, target_names=["Low Risk (0)", "High Risk (1)"])

        metrics_summary[name] = {
            "f1_score": round(f1, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "roc_auc": round(auc_score, 4),
            "confusion_matrix": cm.tolist(),
        }
        cm_dict[name] = cm

        report_lines.append(f"## {name.replace('_', ' ').title()}\n")
        report_lines.append(f"- **Test F1:** `{f1:.4f}` | **Precision:** `{prec:.4f}` | **Recall:** `{rec:.4f}` | **ROC-AUC:** `{auc_score:.4f}`\n")
        report_lines.append("```text\n" + cls_rep + "```\n")
        report_lines.append(f"Confusion Matrix: `{cm.tolist()}`\n\n")

        if f1 > best_f1:
            best_f1 = f1
            best_name = name
            best_model = model
            best_probs = probs

    # FR-1.6: Save classification reports & confusion matrices
    (out_dir / "classification_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    plot_confusion_matrices(cm_dict, fig_dir / "confusion_matrix.png")

    # Save ROC curve data for Module 5 Dashboard (FR-5.1, FR-5.2)
    fpr, tpr, _ = roc_curve(y_test, best_probs)
    roc_payload = {
        "best_model": best_name,
        "roc_auc": metrics_summary[best_name]["roc_auc"],
        "y_test": y_test.tolist(),
        "y_scores": [round(float(p), 6) for p in best_probs],
        "fpr": [round(float(x), 6) for x in fpr],
        "tpr": [round(float(x), 6) for x in tpr],
    }
    (out_dir / "roc_data.json").write_text(json.dumps(roc_payload, indent=2), encoding="utf-8")

    # FR-1.7: Serialize higher-performing model by test-set F1 score + preprocessor
    joblib.dump(best_model, out_dir / "risk_model.joblib")
    joblib.dump(
        {
            "scaler": scaler,
            "prior_history_map": PRIOR_HISTORY_MAP,
            "numeric_cols": NUMERIC_COLS,
            "feature_cols": FEATURE_COLS,
            "best_model_name": best_name,
        },
        out_dir / "risk_preprocessor.joblib",
    )

    full_summary = {
        "cleaning_audit": clean_audit,
        "models": metrics_summary,
        "selected_model": best_name,
        "selected_test_f1": round(best_f1, 4),
    }
    (out_dir / "risk_model_metrics.json").write_text(json.dumps(full_summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 72)
    print("  MODERNA mRNA-VIP — MODULE 1 RISK CLASSIFIER BENCHMARK (TEST SET)")
    print("=" * 72)
    for m_name, m_vals in metrics_summary.items():
        tag = " <-- SELECTED" if m_name == best_name else ""
        print(
            f"  {m_name:<22} | F1: {m_vals['f1_score']:.4f} | "
            f"Prec: {m_vals['precision']:.4f} | Rec: {m_vals['recall']:.4f} | "
            f"AUC: {m_vals['roc_auc']:.4f}{tag}"
        )
    print("=" * 72 + "\n")
    return full_summary


if __name__ == "__main__":
    train_and_evaluate()