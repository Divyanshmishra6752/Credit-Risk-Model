
"""
Credit Risk Model
Milestone 10: Probability Recalibration

Uses sigmoid calibration with cross-validation.
The final test set remains untouched during calibration.
"""

from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score,
    average_precision_score
)

sys.path.insert(0, str(Path(__file__).resolve().parent))

from preprocessing import (
    load_and_prepare_data,
    split_data,
    build_preprocessing_pipeline
)


# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = PROJECT_ROOT / "models"
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"

MODEL_DIR.mkdir(exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

X, y = load_and_prepare_data()

X_train, X_test, y_train, y_test = split_data(X, y)


# --------------------------------------------------
# BASE BALANCED MODEL
# --------------------------------------------------

base_model = Pipeline(steps=[
    (
        "preprocessing",
        build_preprocessing_pipeline(X_train)
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=2000,
            solver="lbfgs",
            class_weight="balanced",
            random_state=42
        )
    )
])


# --------------------------------------------------
# CALIBRATION
# --------------------------------------------------

print("\nTraining calibrated Logistic Regression...")

calibrated_model = CalibratedClassifierCV(
    estimator=base_model,
    method="sigmoid",
    cv=5
)

calibrated_model.fit(X_train, y_train)

print("Calibration training completed.")


# --------------------------------------------------
# TEST SET EVALUATION
# --------------------------------------------------

probabilities = calibrated_model.predict_proba(X_test)[:, 1]

probabilities = np.clip(
    probabilities,
    1e-15,
    1 - 1e-15
)

brier = brier_score_loss(y_test, probabilities)
loss = log_loss(y_test, probabilities)
auc = roc_auc_score(y_test, probabilities)
pr_auc = average_precision_score(y_test, probabilities)

print("\n" + "=" * 55)
print("CALIBRATED MODEL PERFORMANCE")
print("=" * 55)

print(f"Brier Score: {brier:.6f}")
print(f"Log Loss:    {loss:.6f}")
print(f"ROC-AUC:     {auc:.6f}")
print(f"PR-AUC:      {pr_auc:.6f}")


# --------------------------------------------------
# CALIBRATION TABLE
# --------------------------------------------------

actual_rate, predicted_rate = calibration_curve(
    y_test,
    probabilities,
    n_bins=10,
    strategy="quantile"
)

calibration_table = pd.DataFrame({
    "Mean Predicted Probability": predicted_rate,
    "Actual Default Rate": actual_rate
})

print("\nCALIBRATION TABLE")
print(calibration_table.round(4).to_string(index=False))

calibration_table.to_csv(
    PROJECT_ROOT / "reports" / "calibrated_results.csv",
    index=False
)


# --------------------------------------------------
# CALIBRATION CHART
# --------------------------------------------------

plt.figure(figsize=(8, 6))

plt.plot(
    predicted_rate,
    actual_rate,
    marker="o",
    label="Sigmoid Calibrated Model"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect Calibration"
)

plt.xlabel("Mean Predicted Probability")
plt.ylabel("Actual Default Rate")

plt.title("Calibrated Credit Risk Model")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "calibrated_model_curve.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# SAVE MODEL
# --------------------------------------------------

joblib.dump(
    calibrated_model,
    MODEL_DIR / "calibrated_credit_model.joblib"
)

print("\nCalibrated model saved successfully.")
print("Model:", MODEL_DIR / "calibrated_credit_model.joblib")
print("Chart:", FIGURE_DIR / "calibrated_model_curve.png")
