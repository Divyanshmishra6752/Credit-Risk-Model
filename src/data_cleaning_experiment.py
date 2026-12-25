
import os
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss
)

from scipy.stats import ks_2samp


# --------------------------------------------------
# 1. LOAD AND PREPARE DATA
# --------------------------------------------------

DATA_PATH = "data/raw/cs-training.csv"

df = pd.read_csv(DATA_PATH)

# Remove Kaggle's unnecessary index column
df = df.loc[:, ~df.columns.str.startswith("Unnamed:")]

# Remove exact duplicate records
df = df.drop_duplicates().reset_index(drop=True)

target = "SeriousDlqin2yrs"

features = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents"
]

X_original = df[features].copy()
y = df[target].copy()

# --------------------------------------------------
# 2. CREATE CLEANED DATA VERSION
# --------------------------------------------------

X_cleaned = X_original.copy()

delinquency_columns = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate"
]

# Experimental treatment: 96 and 98 become missing
for col in delinquency_columns:
    X_cleaned[col] = X_cleaned[col].replace([96, 98], np.nan)

# Experimental treatment: age zero becomes missing
X_cleaned.loc[X_cleaned["age"] == 0, "age"] = np.nan

print("\nDATA CLEANING SUMMARY")
print("=" * 60)
print("Records after duplicate removal:", len(df))

for col in delinquency_columns:
    count = X_original[col].isin([96, 98]).sum()
    print(f"{col}: {count} values converted to missing")

print("Age zero values converted to missing:",
      (X_original["age"] == 0).sum())

# --------------------------------------------------
# 3. SAME TRAIN-TEST SPLIT FOR BOTH EXPERIMENTS
# --------------------------------------------------

indices = np.arange(len(df))

train_indices, test_indices = train_test_split(
    indices,
    test_size=0.20,
    random_state=42,
    stratify=y
)

y_train = y.iloc[train_indices]
y_test = y.iloc[test_indices]

# --------------------------------------------------
# 4. MODEL TRAINING FUNCTION
# --------------------------------------------------

def train_and_evaluate(X, experiment_name):

    X_train = X.iloc[train_indices]
    X_test = X.iloc[test_indices]

    base_model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=42
        ))
    ])

    calibrated_model = CalibratedClassifierCV(
        estimator=base_model,
        method="sigmoid",
        cv=5
    )

    calibrated_model.fit(X_train, y_train)

    probabilities = calibrated_model.predict_proba(X_test)[:, 1]

    # Performance metrics
    roc_auc = roc_auc_score(y_test, probabilities)
    pr_auc = average_precision_score(y_test, probabilities)
    brier = brier_score_loss(y_test, probabilities)
    logloss = log_loss(y_test, probabilities)

    # Kolmogorov-Smirnov statistic
    ks = ks_2samp(
        probabilities[y_test == 0],
        probabilities[y_test == 1]
    ).statistic

    return {
        "Experiment": experiment_name,
        "ROC-AUC": roc_auc,
        "PR-AUC": pr_auc,
        "Brier Score": brier,
        "Log Loss": logloss,
        "KS Statistic": ks
    }


# --------------------------------------------------
# 5. RUN BOTH EXPERIMENTS
# --------------------------------------------------

print("\nTraining original-data model...")
original_results = train_and_evaluate(
    X_original,
    "Original Data"
)

print("\nTraining cleaned-data model...")
cleaned_results = train_and_evaluate(
    X_cleaned,
    "Experimental Cleaned Data"
)

# --------------------------------------------------
# 6. COMPARE RESULTS
# --------------------------------------------------

comparison = pd.DataFrame([
    original_results,
    cleaned_results
])

print("\nFINAL MODEL COMPARISON")
print("=" * 75)
print(comparison.to_string(index=False))

# --------------------------------------------------
# 7. SAVE REPORT
# --------------------------------------------------

os.makedirs("reports", exist_ok=True)

comparison.to_csv(
    "reports/data_cleaning_comparison.csv",
    index=False
)

print("\nComparison saved to:")
print("reports/data_cleaning_comparison.csv")

print("\nExperiment completed.")

