
"""
Credit Risk Model
Module: Data Preprocessing

Responsibilities:
1. Remove irrelevant identifier columns.
2. Separate target and predictor variables.
3. Split data into training and testing sets.
4. Handle missing values.
5. Scale numerical features.
6. Prevent data leakage using sklearn pipelines.
"""

from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "cs-training.csv"

TARGET_COLUMN = "SeriousDlqin2yrs"

TEST_SIZE = 0.20
RANDOM_STATE = 42


# --------------------------------------------------
# 2. LOAD AND CLEAN STRUCTURAL COLUMNS
# --------------------------------------------------

def load_and_prepare_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    if TARGET_COLUMN not in df.columns:
        raise ValueError("Target column not found.")

    # Remove Kaggle's exported index column if present.
    df = df.loc[
        :,
        ~df.columns.str.startswith("Unnamed:")
    ].copy()

    # Remove exact duplicate records.
    df = df.drop_duplicates().reset_index(drop=True)

    # Separate features and target.
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    if y.isna().any():
        raise ValueError("Target contains missing values.")

    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("Target must contain only 0 and 1.")

    if not X.select_dtypes(include="number").columns.equals(X.columns):
        raise ValueError("Unexpected non-numeric predictor detected.")

    print("\nData successfully prepared.")
    print(f"Records: {len(df):,}")
    print(f"Features: {X.shape[1]}")
    print(f"Target distribution:\n{y.value_counts()}")

    return X, y


# --------------------------------------------------
# 3. TRAIN-TEST SPLIT
# --------------------------------------------------

def split_data(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\nTrain-test split completed.")

    print(f"Training records: {len(X_train):,}")
    print(f"Testing records: {len(X_test):,}")

    print("\nTraining default rate:")
    print(round(y_train.mean() * 100, 2), "%")

    print("\nTesting default rate:")
    print(round(y_test.mean() * 100, 2), "%")

    return X_train, X_test, y_train, y_test


# --------------------------------------------------
# 4. PREPROCESSING PIPELINE
# --------------------------------------------------

def build_preprocessing_pipeline(X_train):

    numerical_features = X_train.select_dtypes(
        include="number"
    ).columns.tolist()

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                numerical_features
            )
        ],
        remainder="drop"
    )

    print("\nPreprocessing pipeline created.")
    print(f"Numerical features: {len(numerical_features)}")

    return preprocessor


# --------------------------------------------------
# 5. EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    X, y = load_and_prepare_data()

    X_train, X_test, y_train, y_test = split_data(X, y)

    preprocessor = build_preprocessing_pipeline(X_train)

    X_train_processed = preprocessor.fit_transform(X_train)

    X_test_processed = preprocessor.transform(X_test)

    print("\nPreprocessing completed successfully.")

    print("Training matrix shape:", X_train_processed.shape)
    print("Testing matrix shape:", X_test_processed.shape)

    print("\nNo data leakage: preprocessing was fitted")
    print("only on the training dataset.")
