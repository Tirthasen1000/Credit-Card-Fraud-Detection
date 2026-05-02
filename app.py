import streamlit as st
import numpy as np
import pandas as pd
import joblib

# =========================
# LOAD MODEL + FEATURES
# =========================
model = joblib.load("models/fraud_model.pkl")
scaler = joblib.load("models/scaler.pkl")
feature_columns = joblib.load("models/feature_columns.pkl")

st.set_page_config(page_title="Fraud Detection", layout="centered")

st.title("💳 Credit Card Fraud Detection System")
st.markdown("### Enter Transaction Details")

# =========================
# USER INPUT
# =========================
amount = st.number_input("Transaction Amount (₹)", min_value=0.0, value=1000.0)
hour = st.slider("Transaction Hour", 0, 23, 12)

location = st.selectbox("Location", ["Kolkata", "Delhi", "Mumbai", "Bangalore", "Chennai"])

transaction_velocity = st.slider("Transactions in last hour", 0, 10, 1)
location_change = st.selectbox("Location Changed?", [0, 1])

# =========================
# FEATURE ENGINEERING
# =========================
is_night = 1 if hour < 6 else 0
is_high_amount = 1 if amount > 5000 else 0

# =========================
# CREATE INPUT DATAFRAME (FIXED)
# =========================
input_df = pd.DataFrame(columns=feature_columns)

# Add empty row
input_df.loc[0] = 0

# Fill values
input_df["hour"] = hour
input_df["amount"] = amount
input_df["is_night"] = is_night
input_df["is_high_amount"] = is_high_amount
input_df["location_change"] = location_change
input_df["transaction_velocity"] = transaction_velocity

# Handle location safely
location_col = f"location_{location}"
if location_col in input_df.columns:
    input_df[location_col] = 1

# =========================
# SCALE + PREDICT
# =========================
input_scaled = scaler.transform(input_df)

prob = model.predict_proba(input_scaled)[0][1]

# =========================
# RISK ENGINE
# =========================
def risk_engine(prob):
    if prob > 0.7:
        return "🚨 HIGH RISK"
    elif prob > 0.3:
        return "⚠️ MEDIUM RISK"
    else:
        return "✅ LOW RISK"

risk = risk_engine(prob)

# =========================
# OUTPUT
# =========================
st.subheader("🔍 Prediction Result")
st.write(f"Fraud Probability: **{prob:.2f}**")
st.write(f"Risk Level: {risk}")

if prob > 0.7:
    st.error("🚨 Transaction Likely Fraudulent!")
elif prob > 0.3:
    st.warning("⚠️ Suspicious Transaction")
else:
    st.success("✅ Transaction Looks Safe")