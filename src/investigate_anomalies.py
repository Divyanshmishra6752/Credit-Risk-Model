import pandas as pd

DATA_PATH = "data/raw/cs-training.csv"

df = pd.read_csv(DATA_PATH)

# Remove the unnecessary Kaggle index column
df = df.loc[:, ~df.columns.str.startswith("Unnamed:")]

delinquency_columns = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate"
]

print("\n1. SPECIAL DELINQUENCY VALUES")
print("=" * 60)

for col in delinquency_columns:
    print(f"\n{col}")
    print(df[col].value_counts().sort_index().tail(15))

    print("\nRecords with values 96 or 98:")
    suspicious = df[df[col].isin([96, 98])]
    print("Count:", len(suspicious))
    print("Default rate:", round(suspicious["SeriousDlqin2yrs"].mean() * 100, 2), "%")

print("\n2. AGE ANOMALIES")
print("=" * 60)

print(df[df["age"] < 18][["age", "SeriousDlqin2yrs"]])

print("\n3. REVOLVING UTILIZATION")
print("=" * 60)

print("Above 1:", (df["RevolvingUtilizationOfUnsecuredLines"] > 1).sum())
print("Above 10:", (df["RevolvingUtilizationOfUnsecuredLines"] > 10).sum())
print("Above 100:", (df["RevolvingUtilizationOfUnsecuredLines"] > 100).sum())

print("\nHighest 10 values:")
print(df["RevolvingUtilizationOfUnsecuredLines"].nlargest(10))

print("\n4. DEBT RATIO")
print("=" * 60)

for threshold in [10, 100, 1000, 10000]:
    print(f"Above {threshold}: {(df['DebtRatio'] > threshold).sum()}")

print("\nHighest 10 values:")
print(df["DebtRatio"].nlargest(10))

print("\n5. INCOME ANOMALIES")
print("=" * 60)

print("Income above 100,000:", (df["MonthlyIncome"] > 100000).sum())
print("Highest 10 incomes:")
print(df["MonthlyIncome"].nlargest(10))

print("\nInvestigation completed.")