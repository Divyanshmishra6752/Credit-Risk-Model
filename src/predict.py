
"""
Credit Risk Model
Milestone 11: Final Prediction Module
"""

from pathlib import Path
import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "calibrated_credit_model.joblib"
)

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


def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Calibrated model not found. "
            "Run src/calibrated_model.py first."
        )

    return joblib.load(MODEL_PATH)


MODEL = load_model()


def classify_risk(probability):

    if probability < 0.05:
        return "Low Risk"

    elif probability < 0.15:
        return "Medium Risk"

    elif probability < 0.30:
        return "High Risk"

    return "Very High Risk"


def predict_credit_risk(input_data):

    if isinstance(input_data, dict):
        input_data = pd.DataFrame([input_data])

    elif isinstance(input_data, pd.DataFrame):
        input_data = input_data.copy()

    else:
        raise TypeError(
            "Input must be a dictionary or DataFrame."
        )

    missing_features = [
        feature for feature in FEATURES
        if feature not in input_data.columns
    ]

    extra_features = [
        feature for feature in input_data.columns
        if feature not in FEATURES
    ]

    if missing_features or extra_features:
        raise ValueError(
            f"Missing features: {missing_features}. "
            f"Unexpected features: {extra_features}."
        )

    input_data = input_data[FEATURES]

    probabilities = MODEL.predict_proba(
        input_data
    )[:, 1]

    return pd.DataFrame({
        "Probability_of_Default": probabilities,
        "Risk_Category": [
            classify_risk(p) for p in probabilities
        ]
    })


if __name__ == "__main__":

    print("Calibrated Credit Risk Model Loaded.")
    print("Model:", MODEL_PATH)
