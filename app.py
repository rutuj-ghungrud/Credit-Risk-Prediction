from math import isfinite
from numbers import Real
from pickle import UnpicklingError
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "credit_risk_model.pkl"
THRESHOLD_PATH = ROOT / "best_threshold.pkl"

FEATURE_COLUMNS = [
    "person_age",
    "person_income",
    "person_home_ownership",
    "person_emp_length",
    "loan_intent",
    "loan_grade",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_default_on_file",
    "cb_person_cred_hist_length",
]


@st.cache_resource
def load_model():
    if not MODEL_PATH.is_file():
        st.error(f"Model file not found: {MODEL_PATH.name}")
        st.stop()

    try:
        from xgboost.core import XGBoostError
    except ImportError as exc:
        st.error(
            "XGBoost is missing from the Python environment running Streamlit. "
            "Install the requirements and launch Streamlit with that same "
            "environment's Python executable."
        )
        with st.expander("How to fix"):
            st.code(
                ".\\venv\\Scripts\\python.exe -m pip install -r requirements.txt\n"
                ".\\venv\\Scripts\\python.exe -m streamlit run app.py",
                language="powershell",
            )
            st.code(str(exc))
        st.stop()

    try:
        return joblib.load(MODEL_PATH)
    except (ImportError, OSError, EOFError, ValueError, UnpicklingError, XGBoostError) as exc:
        st.error(
            "The saved model could not be loaded. Install the project dependencies "
            "from requirements.txt and verify the model file."
        )
        with st.expander("Technical details"):
            st.code(str(exc))
        st.stop()


@st.cache_data
def load_threshold():
    if not THRESHOLD_PATH.is_file():
        st.error(f"Threshold file not found: {THRESHOLD_PATH.name}")
        st.stop()

    value = joblib.load(THRESHOLD_PATH)
    if isinstance(value, bool) or not isinstance(value, Real):
        st.error("The saved threshold must be a numeric value.")
        st.stop()

    threshold = float(value)
    if not isfinite(threshold) or not 0 <= threshold <= 1:
        st.error("The saved threshold must be between 0 and 1.")
        st.stop()
    return threshold


def render_styles():
    st.markdown(
        """
        <style>
        .stApp {
            background: #f3f6fb;
            color: #17243b;
        }
        [data-testid="stHeader"] {
            background: rgba(243, 246, 251, 0.9);
        }
        [data-testid="stWidgetLabel"] *,
        [data-testid="stWidgetLabel"] p,
        [data-testid="stWidgetLabel"] label {
            color: #43536b !important;
            opacity: 1 !important;
        }
        [data-testid="stNumberInput"] input,
        [data-testid="stSelectbox"] [data-baseweb="select"] > div {
            color: #17243b !important;
            background-color: #fff !important;
            border-color: #cbd5e1 !important;
        }
        [data-testid="stNumberInput"] button {
            color: #43536b !important;
            background-color: #f8fafc !important;
        }
        .block-container {
            max-width: 1180px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }
        .hero {
            background: linear-gradient(120deg, #10243e 0%, #174e67 100%);
            border-radius: 22px;
            padding: 2rem 2.2rem;
            color: #fff;
            margin-bottom: 1.5rem;
            box-shadow: 0 14px 32px rgba(16, 36, 62, 0.16);
        }
        .hero h1 {
            color: #fff;
            margin: 0 0 .45rem 0;
            font-size: 2.15rem;
            letter-spacing: -.04em;
        }
        .hero p {
            color: #d7e8ef;
            margin: 0;
            font-size: 1rem;
        }
        div[data-testid="stForm"] {
            background: #fff;
            border: 1px solid #e4eaf2;
            border-radius: 18px;
            padding: 1.25rem 1.4rem;
            box-shadow: 0 8px 22px rgba(22, 42, 70, .05);
        }
        .section-title {
            color: #174e67;
            font-size: 1.1rem;
            font-weight: 700;
            margin: .2rem 0 .8rem 0;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: #fff;
            border-color: #e4eaf2;
            border-radius: 18px;
            box-shadow: 0 8px 22px rgba(22, 42, 70, .05);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


st.set_page_config(
    page_title="Credit Risk Estimator",
    page_icon="📊",
    layout="wide",
)
render_styles()

model = load_model()
saved_threshold = load_threshold()

st.markdown(
    """
    <div class="hero">
        <h1>Credit Risk Estimator</h1>
        <p>Estimate the model's likelihood that a loan application will be accepted.
        Your inputs are used only for this prediction.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## Approval settings")
    st.caption("Adjust the acceptance cutoff for this session.")
    threshold = st.slider(
        "Acceptance cutoff",
        min_value=0.0,
        max_value=1.0,
        value=round(saved_threshold, 4),
        step=0.0001,
        format="%.4f",
    )
    st.metric("Saved acceptance cutoff", f"{saved_threshold:.1%}")
    with st.expander("About this model"):
        st.write(
            "The model predicts loan acceptance: class 1 means accepted, and "
            "class 0 means not accepted."
        )
        st.caption(
            "The threshold in the notebook was selected using the uncalibrated "
            "XGBoost model, while the saved estimator is calibrated. Confirm the "
            "threshold is appropriate before using results for decisions."
        )

st.markdown('<div class="section-title">Applicant and loan details</div>', unsafe_allow_html=True)
st.caption("Fields and categories match the model's training features.")

with st.form("applicant_form"):
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Applicant profile**")
        person_age = st.number_input("Age (years)", min_value=18, max_value=120, value=30)
        person_income = st.number_input(
            "Annual income ($)",
            min_value=1_000,
            max_value=6_000_000,
            value=75_000,
            step=1_000,
        )
        person_emp_length = st.number_input(
            "Employment length (years)",
            min_value=0.0,
            max_value=80.0,
            value=5.0,
            step=1.0,
        )
        person_home_ownership = st.selectbox(
            "Home ownership", ["RENT", "MORTGAGE", "OWN", "OTHER"]
        )
        cb_person_default_on_file = st.selectbox(
            "Historical default on file", ["N", "Y"]
        )
        cb_person_cred_hist_length = st.number_input(
            "Credit history length (years)",
            min_value=0.0,
            max_value=80.0,
            value=7.0,
            step=1.0,
        )

    with right:
        st.markdown("**Loan details**")
        loan_intent = st.selectbox(
            "Loan purpose",
            [
                "PERSONAL",
                "EDUCATION",
                "MEDICAL",
                "VENTURE",
                "HOMEIMPROVEMENT",
                "DEBTCONSOLIDATION",
            ],
        )
        loan_grade = st.selectbox("Loan grade", list("ABCDEFG"), index=1)
        loan_amnt = st.number_input(
            "Loan amount ($)",
            min_value=500,
            max_value=100_000,
            value=10_000,
            step=500,
        )
        loan_int_rate = st.number_input(
            "Interest rate (%)",
            min_value=0.0,
            max_value=50.0,
            value=11.0,
            step=0.1,
        )
        loan_percent_income = st.number_input(
            "Loan-to-income ratio",
            min_value=0.0,
            max_value=2.0,
            value=0.13,
            step=0.01,
            help="Enter as a decimal: 0.20 means the loan is 20% of annual income.",
        )

    submitted = st.form_submit_button(
        "Estimate acceptance probability",
        type="primary",
        use_container_width=True,
    )

if submitted:
    applicant = pd.DataFrame(
        [
            {
                "person_age": person_age,
                "person_income": person_income,
                "person_home_ownership": person_home_ownership,
                "person_emp_length": person_emp_length,
                "loan_intent": loan_intent,
                "loan_grade": loan_grade,
                "loan_amnt": loan_amnt,
                "loan_int_rate": loan_int_rate,
                "loan_percent_income": loan_percent_income,
                "cb_person_default_on_file": cb_person_default_on_file,
                "cb_person_cred_hist_length": cb_person_cred_hist_length,
            }
        ],
        columns=FEATURE_COLUMNS,
    )

    try:
        class_labels = list(model.classes_)
        positive_index = class_labels.index(1)
        probability = float(model.predict_proba(applicant)[0][positive_index])
    except (AttributeError, IndexError, ValueError) as exc:
        st.error(f"Could not score this applicant with the saved model: {exc}")
        st.stop()

    if not isfinite(probability) or not 0 <= probability <= 1:
        st.error("The model returned an invalid probability.")
        st.stop()

    predicted_class = int(probability > threshold)
    st.markdown("---")
    st.markdown(
        '<div class="section-title">Loan acceptance estimate</div>',
        unsafe_allow_html=True,
    )
    result_left, result_right = st.columns([1.25, 1], gap="large")
    with result_left:
        with st.container(border=True):
            st.metric("Probability loan will be accepted", f"{probability:.1%}")
            st.progress(int(probability * 100))
            st.caption(
                f"Current acceptance cutoff: {threshold:.1%}."
            )
    with result_right:
        if predicted_class == 1:
            st.success("Prediction: **Likely to be accepted (class 1)**")
        else:
            st.warning("Prediction: **Likely not to be accepted (class 0)**")
        st.caption(
            "This model estimate is not a guarantee of loan approval or a final "
            "lending decision."
        )
