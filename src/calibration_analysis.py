
"""
Credit Risk Model
Milestone 9: Probability Calibration Analysis
"""

from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import brier_score_loss, log_loss
from sklearn.calibration import calibration_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))

from preprocessing import load_and_prepare_data, split_data


# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT / "models" /
    "balanced_logistic_regression.joblib"
)

REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

REPORT_DIR.mkdir(exist_ok=True)
FIGURE_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# LOAD MODEL AND TEST DATA
# --------------------------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "Balanced model not found. Run model_comparison.py first."
    )

model = joblib.load(MODEL_PATH)

X, y = load_and_prepare_data()

X_train, X_test, y_train, y_test = split_data(X, y)


# --------------------------------------------------
# GENERATE PROBABILITIES
# --------------------------------------------------

probabilities = model.predict_proba(X_test)[:, 1]

# Avoid numerical issues in log loss.
probabilities = np.clip(probabilities, 1e-15, 1 - 1e-15)


# --------------------------------------------------
# CALCULATE CALIBRATION METRICS
# --------------------------------------------------

brier = brier_score_loss(y_test, probabilities)

loss = log_loss(y_test, probabilities)

print("\n" + "=" * 55)
print("PROBABILITY CALIBRATION REPORT")
print("=" * 55)

print(f"Brier Score: {brier:.6f}")
print(f"Log Loss:    {loss:.6f}")


# --------------------------------------------------
# CALIBRATION CURVE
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


# --------------------------------------------------
# SAVE CALIBRATION TABLE
# --------------------------------------------------

calibration_table.to_csv(
    REPORT_DIR / "calibration_table.csv",
    index=False
)


# --------------------------------------------------
# PLOT CALIBRATION CURVE
# --------------------------------------------------

plt.figure(figsize=(8, 6))

plt.plot(
    predicted_rate,
    actual_rate,
    marker="o",
    label="Balanced Logistic Regression"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect Calibration"
)

plt.xlabel("Mean Predicted Probability")
plt.ylabel("Actual Default Rate")

plt.title("Credit Risk Model - Calibration Curve")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "calibration_curve.png",
    dpi=300
)

plt.close()


print("\nCalibration analysis completed.")
print("Calibration table:", REPORT_DIR / "calibration_table.csv")
print("Calibration chart:", FIGURE_DIR / "calibration_curve.png")
