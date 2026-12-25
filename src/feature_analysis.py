
"""
Credit Risk Model
Milestone 12: Feature Importance Analysis
"""

from pathlib import Path
import sys

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.inspection import permutation_importance

sys.path.insert(0, str(Path(__file__).resolve().parent))

from preprocessing import (
    load_and_prepare_data,
    split_data
)


# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT / "models" /
    "calibrated_credit_model.joblib"
)

REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "Calibrated model not found. "
        "Run calibrated_model.py first."
    )

model = joblib.load(MODEL_PATH)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

X, y = load_and_prepare_data()

X_train, X_test, y_train, y_test = split_data(X, y)


# --------------------------------------------------
# PERMUTATION IMPORTANCE
# --------------------------------------------------

print("\nCalculating feature importance...")

importance = permutation_importance(
    model,
    X_test,
    y_test,
    scoring="roc_auc",
    n_repeats=10,
    random_state=42,
    n_jobs=-1
)


# --------------------------------------------------
# CREATE RESULTS TABLE
# --------------------------------------------------

importance_df = pd.DataFrame({

    "Feature": X_test.columns,

    "Importance Mean": importance.importances_mean,

    "Importance Std": importance.importances_std

})

importance_df = importance_df.sort_values(
    by="Importance Mean",
    ascending=False
).reset_index(drop=True)


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

print("\n" + "=" * 65)
print("CREDIT RISK FEATURE IMPORTANCE")
print("=" * 65)

print(
    importance_df.round(5).to_string(index=False)
)


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

importance_df.to_csv(
    REPORT_DIR / "feature_importance.csv",
    index=False
)


# --------------------------------------------------
# VISUALIZATION
# --------------------------------------------------

plot_df = importance_df.sort_values(
    by="Importance Mean",
    ascending=True
)

plt.figure(figsize=(10, 7))

plt.barh(
    plot_df["Feature"],
    plot_df["Importance Mean"],
    xerr=plot_df["Importance Std"]
)

plt.xlabel("Decrease in ROC-AUC after permutation")

plt.ylabel("Features")

plt.title(
    "Permutation Feature Importance - Credit Risk Model"
)

plt.grid(axis="x", alpha=0.3)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "feature_importance.png",
    dpi=300
)

plt.close()


print("\nFeature analysis completed.")

print(
    "CSV saved:",
    REPORT_DIR / "feature_importance.csv"
)

print(
    "Chart saved:",
    FIGURE_DIR / "feature_importance.png"
)
