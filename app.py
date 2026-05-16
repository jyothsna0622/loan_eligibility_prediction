import streamlit as st
import pandas as pd
import joblib

# ================================
# LOAD TRAINED ARTIFACTS
# ================================
model = joblib.load("loan_ensemble_model.pkl")
feature_columns = joblib.load("feature_columns.pkl")

# ================================
# PAGE CONFIG
# ================================
st.set_page_config(
    page_title="Loan Eligibility Predictor",
    layout="centered"
)

st.title("🏦 Loan Eligibility Prediction System")
st.write(
    "Estimate the **probability of loan approval** using financial and credit information."
)

st.markdown("---")

# ================================
# USER INPUT FORM
# ================================
with st.form("loan_form"):

    no_of_dependents = st.selectbox(
        "Number of Dependents",
        [0, 1, 2, 3, 4, 5]
    )

    education = st.selectbox(
        "Education",
        ["Graduate", "Not Graduate"]
    )

    self_employed = st.selectbox(
        "Self Employed",
        ["Yes", "No"]
    )

    income_annum = st.number_input(
        "Annual Income (₹)",
        min_value=0,
        value=600000,
        step=50000
    )

    loan_amount = st.number_input(
        "Loan Amount (₹)",
        min_value=0,
        value=200000,
        step=50000
    )

    # IMPORTANT: loan_term is in YEARS (as per dataset)
    loan_term = st.selectbox(
        "Loan Term (Years)",
        [2, 4, 6, 8, 10, 12, 14, 16, 18, 20]
    )

    cibil_score = st.slider(
        "CIBIL Score",
        min_value=300,
        max_value=900,
        value=750
    )

    residential_assets_value = st.number_input(
        "Residential Assets Value (₹)",
        min_value=0,
        value=300000,
        step=50000
    )

    commercial_assets_value = st.number_input(
        "Commercial Assets Value (₹)",
        min_value=0,
        value=0,
        step=50000
    )

    luxury_assets_value = st.number_input(
        "Luxury Assets Value (₹)",
        min_value=0,
        value=0,
        step=50000
    )

    bank_asset_value = st.number_input(
        "Bank Asset Value (₹)",
        min_value=0,
        value=100000,
        step=50000
    )

    submitted = st.form_submit_button("Predict Eligibility")

# ================================
# PREDICTION LOGIC
# ================================
if submitted:

    # Create input dataframe (MATCH TRAINING DATA)
    input_df = pd.DataFrame([{
        "no_of_dependents": no_of_dependents,
        "education": education.lower(),
        "self_employed": self_employed.lower(),
        "income_annum": income_annum,
        "loan_amount": loan_amount,
        "loan_term": loan_term,  # YEARS
        "cibil_score": cibil_score,
        "residential_assets_value": residential_assets_value,
        "commercial_assets_value": commercial_assets_value,
        "luxury_assets_value": luxury_assets_value,
        "bank_asset_value": bank_asset_value
    }])

    # One-hot encode categorical features
    input_df = pd.get_dummies(
        input_df,
        columns=["education", "self_employed"],
        drop_first=True
    )

    # Align with training feature order
    input_df = input_df.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # Predict probability (NO SCALING for XGBoost)
    approval_probability = model.predict_proba(input_df)[0][1] * 100

    # ================================
    # OUTPUT
    # ================================
    st.markdown("---")
    st.subheader("📊 Prediction Result")

    st.metric(
        label="Estimated Loan Approval Probability",
        value=f"{approval_probability:.2f}%"
    )

    if approval_probability >= 75:
        st.success("High likelihood of loan approval.")
    elif approval_probability >= 50:
        st.warning("Moderate likelihood of loan approval.")
    else:
        st.info("Lower likelihood of approval.")

    st.caption(
        "⚠️ This system is for decision-support only and does not represent a final bank decision."
    )
