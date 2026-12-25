
"""
Borrower Risk Intelligence
Professional Credit Risk Research Dashboard
"""

import sys
import html
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from predict import predict_credit_risk


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Borrower Risk Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ==================================================
# 2. CUSTOM CSS
# ==================================================

st.markdown("""
<style>

.stApp {
    background: #f4f7fb;
}

.block-container {
    max-width: 1350px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

header {
    background: transparent !important;
}

/* HERO HEADER */

.hero {
    background: linear-gradient(120deg, #101d35 0%, #173b64 65%, #245987 100%);
    padding: 38px 42px;
    border-radius: 18px;
    color: white;
    margin-bottom: 28px;
    box-shadow: 0 12px 30px rgba(16, 29, 53, 0.14);
}

.hero-label {
    color: #a9c9ec;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2.5px;
    margin-bottom: 14px;
}

.hero-title {
    font-size: 38px;
    font-weight: 800;
    color: white;
    line-height: 1.2;
    margin: 0;
}

.hero-description {
    color: #d2dfef;
    font-size: 15px;
    line-height: 1.7;
    max-width: 760px;
    margin-top: 13px;
}

.hero-bottom {
    margin-top: 25px;
    padding-top: 17px;
    border-top: 1px solid rgba(255,255,255,0.18);
    color: #c5d5e8;
    font-size: 12px;
    letter-spacing: 0.5px;
}

/* INTRODUCTION */

.intro-title {
    color: #152d4a;
    font-size: 24px;
    font-weight: 750;
    margin-bottom: 5px;
}

.intro-description {
    color: #718096;
    font-size: 14px;
    margin-bottom: 20px;
}

/* SECTION HEADINGS */

.section-title {
    color: #173657;
    font-size: 21px;
    font-weight: 750;
    margin-bottom: 5px;
}

.section-subtitle {
    color: #8190a4;
    font-size: 13px;
    margin-bottom: 20px;
}

/* INPUTS */

div[data-testid="stNumberInput"] label {
    color: #35465c;
    font-weight: 600;
    font-size: 13px;
}

div[data-testid="stNumberInput"] input {
    border-radius: 8px;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: white;
    border-radius: 14px;
    border-color: #e4eaf2;
}

/* BUTTON */

div.stButton > button,
div[data-testid="stFormSubmitButton"] > button {
    background: linear-gradient(100deg, #173d68, #245987);
    color: white;
    border: none;
    border-radius: 9px;
    min-height: 50px;
    font-size: 15px;
    font-weight: 700;
    box-shadow: 0 5px 12px rgba(23, 61, 104, 0.15);
}

div.stButton > button:hover,
div[data-testid="stFormSubmitButton"] > button:hover {
    background: #102d4d;
    color: white;
    border: none;
}

/* RESULTS */

.result-card {
    background: white;
    padding: 25px;
    border-radius: 14px;
    border: 1px solid #e1e8f0;
    box-shadow: 0 5px 15px rgba(20, 45, 75, 0.04);
    min-height: 135px;
}

.result-label {
    color: #77869a;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
    text-transform: uppercase;
}

.result-value {
    color: #173d68;
    font-size: 34px;
    font-weight: 800;
    margin-top: 12px;
}

.result-category {
    color: #173d68;
    font-size: 26px;
    font-weight: 800;
    margin-top: 14px;
}

.result-heading {
    color: #173657;
    font-size: 22px;
    font-weight: 750;
    margin-bottom: 5px;
}

.result-description {
    color: #8190a4;
    font-size: 13px;
    margin-bottom: 18px;
}

/* FOOTER */

.footer {
    text-align: center;
    color: #8995a6;
    font-size: 12px;
    line-height: 1.8;
    padding: 15px 0;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. HERO HEADER
# ==================================================

st.markdown("""
<div class="hero">
<div class="hero-label">CREDIT RISK ANALYTICS &nbsp; | &nbsp; RESEARCH PLATFORM</div>
<div class="hero-title">Borrower Risk Intelligence</div>
<div class="hero-description">
Evaluate borrower financial profiles, examine repayment behaviour
and estimate the likelihood of serious delinquency over a two-year
observation period.
</div>
<div class="hero-bottom">
CALIBRATED LOGISTIC REGRESSION &nbsp; • &nbsp;
10 CREDIT RISK VARIABLES &nbsp; • &nbsp;
MODEL-BASED ASSESSMENT
</div>
</div>
""", unsafe_allow_html=True)


# ==================================================
# 4. MODEL INFORMATION
# ==================================================

with st.expander("Understanding this assessment", expanded=False):

    st.markdown("""
    **Purpose**

    This application estimates the probability of the serious-delinquency
    outcome defined in the Give Me Some Credit dataset.

    **Assessment dimensions**

    - Borrower demographic profile
    - Income and financial obligations
    - Credit utilization and existing credit facilities
    - Historical repayment behaviour

    **Model:** Calibrated Logistic Regression.

    **Important:** This is a research prototype. It is not a loan
    approval system and has not been validated for real-world lending.
    """)


# ==================================================
# 5. BORROWER ASSESSMENT FORM
# ==================================================

st.markdown(
    '<div class="intro-title">Borrower Assessment</div>'
    '<div class="intro-description">'
    'Provide the borrower details to generate a model-based risk estimate.'
    '</div>',
    unsafe_allow_html=True
)


with st.form("borrower_assessment_form"):

    # ----------------------------------------------
    # SECTION 1: BORROWER PROFILE
    # ----------------------------------------------

    with st.container(border=True):

        st.markdown(
            '<div class="section-title">01 &nbsp; Borrower Profile</div>'
            '<div class="section-subtitle">'
            'Demographic and household characteristics.'
            '</div>',
            unsafe_allow_html=True
        )

        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input(
                "Borrower age (years)",
                min_value=18,
                max_value=100,
                value=35
            )

        with col2:
            dependents = st.number_input(
                "Number of dependents",
                min_value=0,
                value=1
            )


    # ----------------------------------------------
    # SECTION 2: FINANCIAL POSITION
    # ----------------------------------------------

    with st.container(border=True):

        st.markdown(
            '<div class="section-title">02 &nbsp; Financial Position</div>'
            '<div class="section-subtitle">'
            'Income, debt obligations and credit exposure.'
            '</div>',
            unsafe_allow_html=True
        )

        col1, col2 = st.columns(2)

        with col1:

            monthly_income = st.number_input(
                "Monthly income",
                min_value=0.0,
                value=5000.0,
                step=500.0,
                help="Enter income in the dataset's currency units."
            )

            debt_ratio = st.number_input(
                "Debt ratio",
                min_value=0.0,
                value=0.40,
                step=0.05,
                format="%.4f",
                help="Debt ratio as defined in the original dataset."
            )

        with col2:

            credit_utilization = st.number_input(
                "Revolving credit utilization",
                min_value=0.0,
                value=0.30,
                step=0.05,
                format="%.4f",
                help="Revolving unsecured credit utilization."
            )

            open_credit_lines = st.number_input(
                "Open credit lines and loans",
                min_value=0,
                value=5
            )

        real_estate_loans = st.number_input(
            "Number of real estate loans or lines",
            min_value=0,
            value=1
        )


    # ----------------------------------------------
    # SECTION 3: REPAYMENT BEHAVIOUR
    # ----------------------------------------------

    with st.container(border=True):

        st.markdown(
            '<div class="section-title">'
            '03 &nbsp; Credit Repayment Behaviour'
            '</div>'
            '<div class="section-subtitle">'
            'Historical frequency of overdue payment instances.'
            '</div>',
            unsafe_allow_html=True
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            late_30_59 = st.number_input(
                "30–59 days past due",
                min_value=0,
                value=0
            )

        with col2:
            late_60_89 = st.number_input(
                "60–89 days past due",
                min_value=0,
                value=0
            )

        with col3:
            late_90 = st.number_input(
                "90+ days past due",
                min_value=0,
                value=0
            )


    st.markdown("<br>", unsafe_allow_html=True)

    submitted = st.form_submit_button(
        "Generate Borrower Risk Assessment",
        use_container_width=True
    )


# ==================================================
# 6. MODEL PREDICTION
# ==================================================

if submitted:

    borrower_data = {

        "RevolvingUtilizationOfUnsecuredLines":
            credit_utilization,

        "age":
            age,

        "NumberOfTime30-59DaysPastDueNotWorse":
            late_30_59,

        "DebtRatio":
            debt_ratio,

        "MonthlyIncome":
            monthly_income,

        "NumberOfOpenCreditLinesAndLoans":
            open_credit_lines,

        "NumberOfTimes90DaysLate":
            late_90,

        "NumberRealEstateLoansOrLines":
            real_estate_loans,

        "NumberOfTime60-89DaysPastDueNotWorse":
            late_60_89,

        "NumberOfDependents":
            dependents
    }

    try:

        result = predict_credit_risk(borrower_data)

        probability = float(
            result["Probability_of_Default"].iloc[0]
        )

        category = str(
            result["Risk_Category"].iloc[0]
        )

        if not 0 <= probability <= 1:
            raise ValueError("Invalid probability returned by model.")

        st.session_state["assessment_result"] = {
            "probability": probability,
            "category": category
        }

    except Exception as error:

        st.session_state.pop("assessment_result", None)

        st.error(f"Assessment could not be generated: {error}")


# ==================================================
# 7. DISPLAY ASSESSMENT RESULTS
# ==================================================

if "assessment_result" in st.session_state:

    result = st.session_state["assessment_result"]

    probability = result["probability"]
    category = html.escape(result["category"])

    st.markdown("---")

    st.markdown(
        '<div class="result-heading">Assessment Summary</div>'
        '<div class="result-description">'
        'Model-generated estimates for the submitted borrower profile.'
        '</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            f'<div class="result-card">'
            f'<div class="result-label">'
            f'Estimated 2-Year Serious Delinquency Probability'
            f'</div>'
            f'<div class="result-value">'
            f'{probability * 100:.2f}%'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True
        )

    with col2:

        st.markdown(
            f'<div class="result-card">'
            f'<div class="result-label">'
            f'Model-Assigned Risk Category'
            f'</div>'
            f'<div class="result-category">'
            f'{category}'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True
        )

    st.markdown("#### Probability Indicator")

    st.progress(probability)

    st.caption(
        f"Estimated target-outcome probability: "
        f"{probability * 100:.2f}%"
    )

    st.info(
        "This estimate relates to the serious-delinquency target "
        "in the training dataset. It is not a guarantee of future "
        "borrower behaviour."
    )

    st.warning(
        "Research limitation: Risk categories and model outputs "
        "are not validated for actual loan approval, rejection "
        "or lending decisions."
    )


# ==================================================
# 8. FOOTER
# ==================================================

st.markdown("---")

st.markdown("""
<div class="footer">
<strong>BORROWER RISK INTELLIGENCE</strong><br>
Credit Risk Research Project | Calibrated Logistic Regression<br>
Educational research prototype — Not validated for real-world lending.
</div>
""", unsafe_allow_html=True)
