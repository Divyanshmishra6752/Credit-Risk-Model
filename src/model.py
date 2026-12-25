
"""
Credit Risk Model
Module: Logistic Regression Training
"""

from pathlib import Path
import sys
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Allow imports from src when executed directly.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from preprocessing import (
    load_and_prepare_data,
    split_data,
    build_preprocessing_pipeline
)


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "logistic_regression.joblib"
TEST_DATA_PATH = MODEL_DIR / "test_results.joblib"


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

X, y = load_and_prepare_data()

X_train, X_test, y_train, y_test = split_data(X, y)


# --------------------------------------------------
# 3. BUILD COMPLETE MODEL PIPELINE
# --------------------------------------------------

preprocessor = build_preprocessing_pipeline(X_train)

model = Pipeline(
    steps=[
        ("preprocessing", preprocessor),
        (
            "classifier",
            LogisticRegression(
                max_iter=2000,
                solver="lbfgs",
                random_state=42
            )
        )
    ]
)


# --------------------------------------------------
# 4. TRAIN MODEL
# --------------------------------------------------

print("\nTraining Logistic Regression...")

model.fit(X_train, y_train)

print("Model training completed.")


# --------------------------------------------------
# 5. GENERATE PREDICTIONS
# --------------------------------------------------

y_probability = model.predict_proba(X_test)[:, 1]

y_prediction = model.predict(X_test)

print("\nPredictions generated.")

print("Total test records:", len(y_test))
print("Predicted defaults:", int(y_prediction.sum()))


# --------------------------------------------------
# 6. SAVE MODEL AND TEST RESULTS
# --------------------------------------------------

joblib.dump(model, MODEL_PATH)

test_results = {
    "y_test": y_test.to_numpy(),
    "y_probability": y_probability,
    "y_prediction": y_prediction,
    "feature_names": X.columns.tolist()
}

joblib.dump(test_results, TEST_DATA_PATH)

print("\nModel saved successfully.")
print("Model location:", MODEL_PATH)

print("\nTest results saved successfully.")
print("Results location:", TEST_DATA_PATH)
