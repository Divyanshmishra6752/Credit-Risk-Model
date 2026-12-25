
"""
Credit Risk Model
Milestone 13: Data Quality and Outlier Audit
"""

from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT / "data" / "raw" / "cs-training.csv"
)

REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

df = df.loc[
    :,
    ~df.columns.str.startswith("Unnamed:")
]

print("\nDATA QUALITY AUDIT")
print("=" * 60)

print("\nDataset shape:", df.shape)


# --------------------------------------------------
# MISSING VALUES
# --------------------------------------------------

missing = pd.DataFrame({
    "Missing Count": df.isnull().sum(),
    "Missing Percentage": (
        df.isnull().mean() * 100
    )
})

print("\nMISSING VALUE REPORT")
print(missing.round(2))


# --------------------------------------------------
# DUPLICATES
# --------------------------------------------------

duplicate_count = df.duplicated().sum()

print("\nExact duplicate records:", duplicate_count)


# --------------------------------------------------
# DESCRIPTIVE STATISTICS
# --------------------------------------------------

print("\nNUMERICAL SUMMARY")

print(
    df.describe(
        percentiles=[0.01, 0.25, 0.50, 0.75, 0.95, 0.99]
    ).T.round(3)
)


# --------------------------------------------------
# EXTREME VALUE AUDIT
# --------------------------------------------------

feature_columns = [
    col for col in df.columns
    if col != "SeriousDlqin2yrs"
]

outlier_report = []

for column in feature_columns:

    series = df[column].dropna()

    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)

    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outliers = (
        (series < lower_bound) |
        (series > upper_bound)
    )

    outlier_report.append({

        "Feature": column,

        "Outlier Count": int(outliers.sum()),

        "Outlier Percentage": (
            outliers.mean() * 100
        ),

        "Minimum": series.min(),

        "Maximum": series.max(),

        "Lower IQR Bound": lower_bound,

        "Upper IQR Bound": upper_bound
    })


outlier_df = pd.DataFrame(outlier_report)

print("\nOUTLIER REPORT")

print(
    outlier_df.round(3).to_string(index=False)
)


# --------------------------------------------------
# BASIC DOMAIN CHECKS
# --------------------------------------------------

print("\nDOMAIN CHECKS")

checks = {

    "Age below 18": (df["age"] < 18).sum(),

    "Negative monthly income": (
        df["MonthlyIncome"] < 0
    ).sum(),

    "Negative dependents": (
        df["NumberOfDependents"] < 0
    ).sum(),

    "Negative credit lines": (
        df["NumberOfOpenCreditLinesAndLoans"] < 0
    ).sum(),

    "Negative debt ratio": (
        df["DebtRatio"] < 0
    ).sum(),

    "Negative revolving utilization": (
        df["RevolvingUtilizationOfUnsecuredLines"] < 0
    ).sum()
}

for name, count in checks.items():

    print(f"{name}: {count}")


# --------------------------------------------------
# SAVE REPORTS
# --------------------------------------------------

missing.to_csv(
    REPORT_DIR / "missing_values_report.csv"
)

outlier_df.to_csv(
    REPORT_DIR / "outlier_report.csv",
    index=False
)

print("\nData quality audit completed.")

print("Reports saved in:", REPORT_DIR)
