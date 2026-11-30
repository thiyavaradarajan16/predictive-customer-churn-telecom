from pathlib import Path
import sys
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import add_features

st.set_page_config(page_title="ConnectTel | Churn Risk", page_icon="📊", layout="wide")
st.title("ConnectTel Customer Churn Predictor")
st.caption("Estimate churn risk and help the retention team prioritize outreach.")
model_path = ROOT / "models" / "best_churn_model.joblib"
if not model_path.exists():
    st.error("No trained model found. Run `python -m src.train` from the project folder first.")
    st.stop()
model = joblib.load(model_path)

with st.form("customer_form"):
    left, right = st.columns(2)
    with left:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
        partner = st.selectbox("Has partner", ["Yes", "No"])
        dependents = st.selectbox("Has dependents", ["Yes", "No"])
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        phone = st.selectbox("Phone service", ["Yes", "No"])
        multiple = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
        internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
        security = st.selectbox("Online security", ["Yes", "No", "No internet service"])
        backup = st.selectbox("Online backup", ["Yes", "No", "No internet service"])
    with right:
        protection = st.selectbox("Device protection", ["Yes", "No", "No internet service"])
        tech = st.selectbox("Tech support", ["Yes", "No", "No internet service"])
        tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        movies = st.selectbox("Streaming movies", ["Yes", "No", "No internet service"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless billing", ["Yes", "No"])
        payment = st.selectbox("Payment method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
        monthly = st.number_input("Monthly charges ($)", min_value=0.0, max_value=300.0, value=70.0)
        total = st.number_input("Total charges ($)", min_value=0.0, max_value=20000.0, value=float(monthly * tenure))
    submitted = st.form_submit_button("Predict churn risk", type="primary")

if submitted:
    customer = pd.DataFrame([{
        "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
        "tenure": tenure, "PhoneService": phone, "MultipleLines": multiple,
        "InternetService": internet, "OnlineSecurity": security, "OnlineBackup": backup,
        "DeviceProtection": protection, "TechSupport": tech, "StreamingTV": tv,
        "StreamingMovies": movies, "Contract": contract, "PaperlessBilling": paperless,
        "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total
    }])
    customer = add_features(customer)
    customer = customer.drop(columns=["TotalCharges"], errors="ignore")
    probability = float(model.predict_proba(customer)[0, 1])
    if probability < 0.30:
        risk, advice = "Low", "Maintain service quality and continue regular engagement."
    elif probability < 0.60:
        risk, advice = "Medium", "Review service usage and offer a relevant plan or support check-in."
    else:
        risk, advice = "High", "Prioritize personal outreach; investigate billing or service concerns and consider a tailored retention offer."
    st.subheader("Prediction")
    st.metric("Estimated churn probability", f"{probability:.1%}")
    st.markdown(f"### Risk level: **{risk}**")
    st.info(advice)
    st.caption("Risk bands are operational thresholds, not calibrated business guarantees. Validate offers with the retention team.")
