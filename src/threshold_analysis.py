
"""
Credit Risk Model
Milestone 7: Threshold Optimization
"""

from pathlib import Path
import joblib
import pandas as pd
import numpy as np

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_PATH = (
    PROJECT_ROOT / "models" / "test_results.joblib"
)


def load_results():

    if not RESULTS_PATH.exists():
        raise FileNotFoundError(
            "Run src/model.py first."
        )

    results = joblib.load(RESULTS_PATH)

    return (
        np.asarray(results["y_test"]),
        np.asarray(results["y_probability"])
    )


def analyze_thresholds(y_true, probabilities):

    thresholds = [
        0.05,
        0.10,
        0.15,
        0.20,
        0.25,
        0.30,
        0.40,
        0.50
    ]

    analysis = []

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1]
        ).ravel()

        analysis.append({

            "Threshold": threshold,

            "Precision": precision_score(
                y_true,
                predictions,
                zero_division=0
            ),

            "Recall": recall_score(
                y_true,
                predictions,
                zero_division=0
            ),

            "F1 Score": f1_score(
                y_true,
                predictions,
                zero_division=0
            ),

            "True Positives": tp,
            "False Positives": fp,
            "True Negatives": tn,
            "False Negatives": fn,

            "Flagged Borrowers": int(
                predictions.sum()
            )
        })

    return pd.DataFrame(analysis)


if __name__ == "__main__":

    y_true, probabilities = load_results()

    results = analyze_thresholds(
        y_true,
        probabilities
    )

    print("\nTHRESHOLD ANALYSIS")
    print("=" * 100)

    print(
        results.round(4).to_string(index=False)
    )

    output_path = (
        PROJECT_ROOT / "reports" /
        "threshold_analysis.csv"
    )

    results.to_csv(
        output_path,
        index=False
    )

    print("\nAnalysis saved to:", output_path)
