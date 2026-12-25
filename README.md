<img width="1917" height="1078" alt="image" src="https://github.com/user-attachments/assets/8c185d44-01a4-4338-83be-b4e7adf77571" />

# Credit Risk Modelling & Borrower Delinquency Prediction

A machine learning project focused on identifying borrowers with an elevated risk of serious credit delinquency within a two-year period. The project combines credit-risk modelling, probability calibration, threshold optimization, cost-sensitive evaluation and an interactive Streamlit dashboard.

## Project Overview

Credit risk assessment is an important part of lending and financial risk management. Financial institutions need to estimate the likelihood of borrower delinquency while balancing the cost of incorrectly approving high-risk borrowers against rejecting creditworthy applicants.

This project develops a credit-risk assessment framework using historical borrower data and Logistic Regression.

**Key objectives:**
- Estimate the probability of serious borrower delinquency within two years.
- Identify important borrower-level credit risk indicators.
- Compare Logistic Regression modelling approaches.
- Improve probability estimates through calibration.
- Evaluate classification thresholds using different false-negative cost assumptions.
- Present borrower risk assessments through an interactive dashboard.

## Dataset

**Dataset:** Give Me Some Credit  
**Source:** Kaggle

The dataset contains historical borrower information, including credit utilization, age, debt ratio, income and repayment behaviour.

Target variable:

`SeriousDlqin2yrs`

- `0` — No serious delinquency within two years.
- `1` — Serious delinquency within two years.

**Data preparation:**
- Removed duplicate observations.
- Removed the unnecessary index column.
- Examined missing values and unusual observations.
- Investigated special values in delinquency-related variables.
- Prepared numerical features for model training.

The cleaned dataset contains approximately 149,391 observations and 10 predictor variables.

## Features Used

| Feature | Description |
|---|---|
| RevolvingUtilizationOfUnsecuredLines | Credit utilization ratio |
| age | Borrower's age |
| NumberOfTime30-59DaysPastDueNotWorse | Recent payment delinquency |
| DebtRatio | Debt-to-income-related ratio |
| MonthlyIncome | Monthly borrower income |
| NumberOfOpenCreditLinesAndLoans | Open credit accounts and loans |
| NumberOfTimes90DaysLate | Severe repayment delays |
| NumberRealEstateLoansOrLines | Real estate-related credit accounts |
| NumberOfTime60-89DaysPastDueNotWorse | Intermediate repayment delays |
| NumberOfDependents | Number of dependents |

## Modelling Approach

The project evaluates multiple Logistic Regression configurations:

1. **Baseline Logistic Regression** — Establishes a benchmark classification model.
2. **Class-Weighted Logistic Regression** — Addresses the imbalance between delinquent and non-delinquent borrowers.
3. **Calibrated Logistic Regression** — Applies probability calibration using sigmoid calibration to improve the reliability of predicted probabilities.

### Model Evaluation

The modelling framework considers:

- ROC-AUC
- Precision-Recall AUC
- Precision
- Recall
- F1-score
- Brier Score
- Log Loss
- Confusion Matrix

Probability calibration is particularly relevant in credit risk because predicted probabilities are more useful when they reasonably reflect observed event frequencies.

## Cost-Sensitive Threshold Analysis

A default classification threshold of 0.50 is not necessarily appropriate for credit-risk assessment.

This project evaluates alternative decision thresholds using different assumed false-negative costs.

| False-negative cost assumption | Purpose |
|---|---|
| 2× | Lower penalty for missed delinquency |
| 5× | Moderate penalty |
| 10× | Higher penalty |
| 20× | Very high penalty |

The analysis demonstrates how threshold selection changes the balance between identifying risky borrowers and incorrectly flagging borrowers who would not become seriously delinquent.

**Important:** These are illustrative cost assumptions, not actual banking loss estimates.

## Interactive Dashboard

The Streamlit dashboard allows users to enter borrower information and obtain a model-based risk assessment.

**Dashboard capabilities:**
- Borrower profile inputs.
- Financial position assessment.
- Credit repayment behaviour inputs.
- Estimated two-year serious delinquency probability.
- Model-assigned risk category.

The dashboard is intended as an interactive demonstration of the modelling workflow, not an operational lending decision system.

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Streamlit
- Matplotlib / Seaborn (where used for analysis)

## Project Structure

```text
Credit-Risk-Model/
│
├── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── logistic_regression.joblib
│   ├── balanced_logistic_regression.joblib
│   ├── calibrated_credit_model.joblib
│   └── final_credit_risk_model.joblib
│
├── reports/
│   ├── model_comparison.csv
│   └── final_test_evaluation.csv
│
├── src/
│   ├── predict.py
│   └── threshold_validation.py
│
├── .gitignore
└── README.md
```

*Note: Raw and processed datasets are excluded from the repository. The exact files available may vary as the project develops.*

## Installation & Execution

### 1. Clone the repository

```bash
git clone https://github.com/Divyanshmishra6752/Credit-Risk-Model.git
```

```bash
cd Credit-Risk-Model
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

Install the project dependencies used by the application and modelling scripts:

```bash
pip install pandas numpy scikit-learn joblib streamlit matplotlib seaborn
```

### 4. Prepare the dataset

Download the Give Me Some Credit dataset from Kaggle and place the training file at:

```text
data/raw/cs-training.csv
```

### 5. Run the dashboard

```bash
streamlit run app.py
```

## Limitations

- The dataset is historical and may not represent current lending conditions.
- The target captures serious delinquency within two years, not every form of loan default.
- Class imbalance affects model evaluation and threshold selection.
- Probability calibration does not guarantee accurate predictions across every borrower segment.
- The cost assumptions used in threshold analysis are illustrative.
- The model has not been validated for real-world lending decisions, regulatory compliance or production deployment.

## Future Improvements

- External validation using a separate credit dataset.
- More comprehensive calibration and stability testing.
- Explainability using SHAP or other model interpretation techniques.
- Fairness and borrower-segment analysis.
- Integration with a real-time credit assessment workflow.

## Disclaimer

This project is developed for educational, research and portfolio demonstration purposes. It is not a substitute for a regulated credit-scoring system or professional lending assessment.
