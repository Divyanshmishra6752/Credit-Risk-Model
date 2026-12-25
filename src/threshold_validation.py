
import os
import joblib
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
    log_loss,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

DATA_PATH = "data/raw/cs-training.csv"
MODEL_PATH = "models/final_credit_risk_model.joblib"
REPORT_PATH = "reports/final_test_evaluation.csv"

TARGET = "SeriousDlqin2yrs"

FEATURES = [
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

SELECTED_THRESHOLD = 0.10


# --------------------------------------------------
# 2. LOAD AND CLEAN DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

df = df.drop_duplicates()

delinquency_columns = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
    "NumberOfTime60-89DaysPastDueNotWorse"
]

for column in delinquency_columns:
    df[column] = df[column].replace([96, 98], np.nan)

df["age"] = df["age"].replace(0, np.nan)

X = df[FEATURES]
y = df[TARGET]

print("\nDATA PREPARATION")
print("=" * 60)
print("Records:", len(df))
print("Features:", len(FEATURES))
print("Default rate:", round(y.mean() * 100, 2), "%")


# --------------------------------------------------
# 3. TRAIN / VALIDATION / TEST SPLIT
# --------------------------------------------------

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.25,
    random_state=42,
    stratify=y_train_val
)

print("\nDATA SPLIT")
print("=" * 60)
print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Test records:", len(X_test))


# --------------------------------------------------
# 4. BUILD AND TRAIN MODEL
# --------------------------------------------------

base_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        solver="lbfgs",
        random_state=42
    ))
])

model = CalibratedClassifierCV(
    estimator=base_pipeline,
    method="sigmoid",
    cv=5
)

model.fit(X_train, y_train)

print("\nMODEL TRAINING COMPLETED")


# --------------------------------------------------
# 5. VALIDATION THRESHOLD ANALYSIS
# --------------------------------------------------

val_probabilities = model.predict_proba(X_val)[:, 1]

thresholds = [
    0.05, 0.075, 0.10, 0.125, 0.15,
    0.175, 0.20, 0.25, 0.30, 0.40, 0.50
]

results = []

for threshold in thresholds:

    predictions = (
        val_probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    ).ravel()

    results.append({
        "Threshold": threshold,
        "Precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_val, predictions, zero_division=0
        ),
        "Specificity": tn / (tn + fp),
        "True Positives": tp,
        "False Positives": fp,
        "True Negatives": tn,
        "False Negatives": fn,
        "Flagged Percentage": (
            predictions.sum() / len(predictions)
        ) * 100
    })

comparison = pd.DataFrame(results)


# --------------------------------------------------
# 6. COST-BASED THRESHOLD ANALYSIS
# --------------------------------------------------

false_negative_cost_ratios = [2, 5, 10, 20]

for ratio in false_negative_cost_ratios:

    comparison[f"Cost_FN_{ratio}x"] = (
        comparison["False Positives"]
        + ratio * comparison["False Negatives"]
    )

print("\nCOST-BASED THRESHOLD ANALYSIS")
print("=" * 100)

cost_columns = [
    "Threshold",
    "False Positives",
    "False Negatives",
    "Cost_FN_2x",
    "Cost_FN_5x",
    "Cost_FN_10x",
    "Cost_FN_20x"
]

print(comparison[cost_columns].to_string(index=False))

print("\nBEST THRESHOLD UNDER EACH COST SCENARIO")

for ratio in false_negative_cost_ratios:

    column = f"Cost_FN_{ratio}x"

    best_row = comparison.loc[
        comparison[column].idxmin()
    ]

    print(
        f"False negative cost {ratio}x: "
        f"Threshold = {best_row['Threshold']:.3f}, "
        f"Total cost = {best_row[column]:.0f}"
    )


# --------------------------------------------------
# 7. FINAL TEST-SET EVALUATION
# --------------------------------------------------

print("\nFINAL TEST-SET EVALUATION")
print("=" * 70)

# Test probabilities are generated only after
# model training and threshold selection.

test_probabilities = model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= SELECTED_THRESHOLD
).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1]
).ravel()

test_metrics = {
    "Threshold": SELECTED_THRESHOLD,
    "ROC-AUC": roc_auc_score(
        y_test, test_probabilities
    ),
    "PR-AUC": average_precision_score(
        y_test, test_probabilities
    ),
    "Brier Score": brier_score_loss(
        y_test, test_probabilities
    ),
    "Log Loss": log_loss(
        y_test, test_probabilities
    ),
    "Precision": precision_score(
        y_test, test_predictions, zero_division=0
    ),
    "Recall": recall_score(
        y_test, test_predictions, zero_division=0
    ),
    "F1 Score": f1_score(
        y_test, test_predictions, zero_division=0
    ),
    "Specificity": tn / (tn + fp),
    "True Positives": tp,
    "False Positives": fp,
    "True Negatives": tn,
    "False Negatives": fn,
    "Flagged Percentage": (
        test_predictions.sum() / len(test_predictions)
    ) * 100
}

for metric, value in test_metrics.items():
    print(f"{metric}: {value:.6f}" if isinstance(
        value, (float, np.floating)
    ) else f"{metric}: {value}")


# --------------------------------------------------
# 8. SAVE FINAL MODEL AND REPORT
# --------------------------------------------------

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

joblib.dump(model, MODEL_PATH)

pd.DataFrame(
    [test_metrics]
).to_csv(REPORT_PATH, index=False)

print("\nFILES SAVED")
print("Model:", MODEL_PATH)
print("Report:", REPORT_PATH)

print("\nFINAL TEST EVALUATION COMPLETED")
