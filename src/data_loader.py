
"""
Credit Risk Model
Module: Data Loading and Validation

Purpose:
    Load the raw Kaggle Give Me Some Credit dataset,
    validate its structure, and generate basic summaries.
"""

from pathlib import Path

import pandas as pd


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_PATH = (
    PROJECT_ROOT / "data" / "raw" / "cs-training.csv"
)

TARGET_COLUMN = "SeriousDlqin2yrs"


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

def load_raw_data(file_path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """
    Load the raw credit-risk dataset from CSV.

    Parameters:
        file_path: Location of the CSV file.

    Returns:
        pandas DataFrame.
    """

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {file_path}\n"
            "Place cs-training.csv inside data/raw/."
        )

    df = pd.read_csv(file_path)

    if df.empty:
        raise ValueError("The dataset is empty.")

    print("\nDataset successfully loaded.")
    print(f"File location: {file_path}")

    return df


# --------------------------------------------------
# 3. VALIDATE DATASET
# --------------------------------------------------

def validate_dataset(df: pd.DataFrame) -> None:
    """
    Check the basic structure and target variable.
    """

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' is missing."
        )

    if df[TARGET_COLUMN].isna().any():
        raise ValueError(
            "Target variable contains missing values."
        )

    invalid_targets = set(df[TARGET_COLUMN].unique()) - {0, 1}

    if invalid_targets:
        raise ValueError(
            f"Unexpected target values: {invalid_targets}"
        )

    print("\nDataset validation passed.")


# --------------------------------------------------
# 4. GENERATE DATASET SUMMARY
# --------------------------------------------------

def dataset_summary(df: pd.DataFrame) -> None:
    """
    Display essential dataset information.
    """

    print("\n" + "=" * 55)
    print("CREDIT RISK DATASET SUMMARY")
    print("=" * 55)

    print(f"\nNumber of records: {df.shape[0]:,}")
    print(f"Number of columns: {df.shape[1]}")

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes)

    print("\nFirst five records:")
    print(df.head())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate records:")
    print(df.duplicated().sum())

    print("\nTarget variable distribution:")
    print(df[TARGET_COLUMN].value_counts())

    print("\nTarget variable percentage:")
    print(
        df[TARGET_COLUMN]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    print("\nDescriptive statistics:")
    print(df.describe().T)


# --------------------------------------------------
# 5. EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    data = load_raw_data()

    validate_dataset(data)

    dataset_summary(data)
