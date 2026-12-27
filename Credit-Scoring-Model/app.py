from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "credit_scoring_demo.joblib"
RESULTS_PATH = ROOT / "model_results.csv"

st.set_page_config(page_title="Credit Scoring ML Demo", page_icon="📊", layout="centered")
st.title("📊 Credit Scoring Model — Educational Demo")
st.warning(
    "Synthetic demonstration only. Do not use this app or its predictions "
    "to make real credit, lending, employment, housing, or other decisions."
)

if not MODEL_PATH.exists():
    st.error("Model not found. First run: python src\\generate_data.py, then python src\\train.py")
    st.stop()

model = joblib.load(MODEL_PATH)
st.caption("Enter sample values to see how the trained demonstration model behaves.")

with st.form("demo_inputs"):
    annual_income = st.number_input("Annual income (₹)", min_value=0, max_value=20_000_000, value=600_000, step=10_000)
    monthly_debt = st.number_input("Monthly debt payments (₹)", min_value=0, max_value=1_000_000, value=15_000, step=1_000)
    payment_history_score = st.slider("On-time payments in last 12 months", 0, 12, 10)
    credit_utilization = st.slider("Credit utilization (0.0 to 1.2)", 0.0, 1.2, 0.35, 0.01)
    account_age_years = st.slider("Account age (years)", 0, 25, 5)
    recent_late_payments = st.slider("Recent late-payment count (demo input)", 0, 6, 1)
    submitted = st.form_submit_button("Run demonstration")

if submitted:
    monthly_income = annual_income / 12
    dti = monthly_debt / monthly_income if monthly_income > 0 else 0.0
    sample = pd.DataFrame([{
        "annual_income": annual_income,
        "monthly_debt": monthly_debt,
        "payment_history_score": payment_history_score,
        "credit_utilization": credit_utilization,
        "account_age_years": account_age_years,
        "recent_late_payments": recent_late_payments,
        "debt_to_income_ratio": dti,
    }])
    probability = float(model.predict_proba(sample)[0, 1])
    st.metric("Demo model probability for class 1", f"{probability:.1%}")
    st.info("This is a model output on synthetic training data, not a real credit score or lending recommendation.")

if RESULTS_PATH.exists():
    st.subheader("Model comparison")
    st.dataframe(pd.read_csv(RESULTS_PATH), use_container_width=True)
else:
    st.info("Train the models to generate the comparison table.")
