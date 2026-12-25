
"""
Credit Risk Model
Milestone 5: Class Imbalance and Model Comparison
"""

from pathlib import Path
import sys
import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

sys.path.insert(0, str(Path(__file__).resolve().parent))

from preprocessing import (
    load_and_prepare_data,
    split_data,
    build_preprocessing_pipeline
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"

MODEL_DIR.mkdir(exist_ok=True)


# 1. Load and split dataset

X, y = load_and_prepare_data()

X_train, X_test, y_train, y_test = split_data(X, y)


# 2. Define two models

models = {
    "Baseline Logistic Regression": LogisticRegression(
        max_iter=2000,
        solver="lbfgs",
        random_state=42
    ),

    "Balanced Logistic Regression": LogisticRegression(
        max_iter=2000,
        solver="lbfgs",
        class_weight="balanced",
        random_state=42
    )
}


# 3. Train and evaluate

results = []
trained_models = {}

for model_name, classifier in models.items():

    print(f"\nTraining: {model_name}")

    preprocessor = build_preprocessing_pipeline(X_train)

    pipeline = Pipeline(steps=[
        ("preprocessing", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    probabilities = pipeline.predict_proba(X_test)[:, 1]
    predictions = pipeline.predict(X_test)

    metrics = {
        "Model": model_name,
        "ROC-AUC": roc_auc_score(y_test, probabilities),
        "PR-AUC": average_precision_score(y_test, probabilities),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        )
    }

    results.append(metrics)
    trained_models[model_name] = pipeline

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))


# 4. Display comparison

comparison = pd.DataFrame(results)

print("\n" + "=" * 70)
print("MODEL PERFORMANCE COMPARISON")
print("=" * 70)

print(comparison.to_string(index=False))


# 5. Save results and models

comparison.to_csv(
    MODEL_DIR / "model_comparison.csv",
    index=False
)

joblib.dump(
    trained_models["Balanced Logistic Regression"],
    MODEL_DIR / "balanced_logistic_regression.joblib"
)

print("\nComparison saved successfully.")
print("Balanced model saved successfully.")
