
"""
Credit Risk Model
Module: Model Evaluation

Metrics:
- ROC-AUC
- KS Statistic
- Precision
- Recall
- F1 Score
- Confusion Matrix
- Precision-Recall Curve
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve,
    average_precision_score
)

from scipy.stats import ks_2samp


# --------------------------------------------------
# 1. PATH CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports" / "figures"

RESULTS_PATH = MODEL_DIR / "test_results.joblib"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD TEST RESULTS
# --------------------------------------------------

def load_test_results():

    if not RESULTS_PATH.exists():
        raise FileNotFoundError(
            "Test results not found. Run src/model.py first."
        )

    results = joblib.load(RESULTS_PATH)

    y_true = np.asarray(results["y_test"])
    y_probability = np.asarray(results["y_probability"])
    y_prediction = np.asarray(results["y_prediction"])

    return y_true, y_probability, y_prediction


# --------------------------------------------------
# 3. CALCULATE KS STATISTIC
# --------------------------------------------------

def calculate_ks(y_true, y_probability):

    default_scores = y_probability[y_true == 1]
    non_default_scores = y_probability[y_true == 0]

    ks_statistic, p_value = ks_2samp(
        default_scores,
        non_default_scores
    )

    return ks_statistic, p_value


# --------------------------------------------------
# 4. MODEL PERFORMANCE
# --------------------------------------------------

def evaluate_model(y_true, y_probability, y_prediction):

    auc = roc_auc_score(y_true, y_probability)

    ks, p_value = calculate_ks(
        y_true,
        y_probability
    )

    precision = precision_score(
        y_true,
        y_prediction,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_prediction,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_prediction,
        zero_division=0
    )

    pr_auc = average_precision_score(
        y_true,
        y_probability
    )

    print("\n" + "=" * 55)
    print("CREDIT RISK MODEL PERFORMANCE")
    print("=" * 55)

    print(f"ROC-AUC:       {auc:.4f}")
    print(f"KS Statistic:  {ks:.4f}")
    print(f"KS P-value:    {p_value:.6g}")
    print(f"Precision:     {precision:.4f}")
    print(f"Recall:        {recall:.4f}")
    print(f"F1 Score:      {f1:.4f}")
    print(f"PR-AUC:        {pr_auc:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_prediction,
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_prediction))

    return auc, ks, pr_auc


# --------------------------------------------------
# 5. ROC CURVE
# --------------------------------------------------

def plot_roc_curve(y_true, y_probability):

    fpr, tpr, thresholds = roc_curve(
        y_true,
        y_probability
    )

    auc = roc_auc_score(
        y_true,
        y_probability
    )

    plt.figure(figsize=(8, 6))

    plt.plot(
        fpr,
        tpr,
        label=f"Logistic Regression (AUC={auc:.3f})"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Credit Risk Model")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "roc_curve.png",
        dpi=300
    )

    plt.close()


# --------------------------------------------------
# 6. PRECISION-RECALL CURVE
# --------------------------------------------------

def plot_precision_recall_curve(y_true, y_probability):

    precision, recall, thresholds = precision_recall_curve(
        y_true,
        y_probability
    )

    ap = average_precision_score(
        y_true,
        y_probability
    )

    plt.figure(figsize=(8, 6))

    plt.plot(
        recall,
        precision,
        label=f"Average Precision={ap:.3f}"
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")

    plt.title("Precision-Recall Curve")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "precision_recall_curve.png",
        dpi=300
    )

    plt.close()


# --------------------------------------------------
# 7. EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    y_true, y_probability, y_prediction = load_test_results()

    evaluate_model(
        y_true,
        y_probability,
        y_prediction
    )

    plot_roc_curve(
        y_true,
        y_probability
    )

    plot_precision_recall_curve(
        y_true,
        y_probability
    )

    print("\nEvaluation completed successfully.")

    print("Charts saved in:", REPORT_DIR)
