import streamlit as st
import numpy as np
import joblib

# -----------------------
# LOAD MODEL
# -----------------------
model = joblib.load("logistic_regression_model.pkl")

# -----------------------
# UI DESIGN
# -----------------------
st.set_page_config(page_title="Heart Disease Predictor", layout="centered")

st.title("❤️ Heart Disease Prediction System")
st.write("Fill patient details to predict risk of heart disease.")

# -----------------------
# INPUT SECTION
# -----------------------

col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 20, 100, 40)
    bp = st.slider("Resting Blood Pressure", 80, 200, 120)
    chol = st.slider("Cholesterol", 100, 400, 200)
    maxhr = st.slider("Max Heart Rate", 60, 220, 150)

with col2:
    sex = st.selectbox("Gender", ["Male", "Female"])
    fbs = st.selectbox("Fasting Blood Sugar > 120", ["No", "Yes"])
    angina = st.selectbox("Exercise Induced Angina", ["No", "Yes"])

cp = st.selectbox("Chest Pain Type", ["ATA", "NAP", "TA", "ASY"])
slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

oldpeak = st.slider("Oldpeak (ST Depression)", 0.0, 6.0, 1.0)

# -----------------------
# ENCODING LOGIC
# -----------------------

Sex_M = 1 if sex == "Male" else 0
FastingBS = 1 if fbs == "Yes" else 0
ExerciseAngina_Y = 1 if angina == "Yes" else 0

ChestPainType_ATA = 1 if cp == "ATA" else 0
ChestPainType_NAP = 1 if cp == "NAP" else 0
ChestPainType_TA = 1 if cp == "TA" else 0
# ASY = all 0

# (Removed ECG for simplicity → set default = Normal)
RestingECG_Normal = 1
RestingECG_ST = 0

ST_Slope_Flat = 1 if slope == "Flat" else 0
ST_Slope_Up = 1 if slope == "Up" else 0
# Down = all 0

# -----------------------
# FINAL INPUT (ORDER SAME AS TRAINING)
# -----------------------

input_data = np.array([[ 
    age,
    bp,
    chol,
    FastingBS,
    maxhr,
    oldpeak,
    Sex_M,
    ChestPainType_ATA,
    ChestPainType_NAP,
    ChestPainType_TA,
    RestingECG_Normal,
    RestingECG_ST,
    ExerciseAngina_Y,
    ST_Slope_Flat,
    ST_Slope_Up
]])

# -----------------------
# PREDICTION
# -----------------------

if st.button("🔍 Predict Risk"):
    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)

    risk = probability[0][1] * 100

    st.subheader("Result:")

    if prediction[0] == 1:
        st.error(f"⚠️ High Risk of Heart Disease\n\nRisk Score: {risk:.2f}%")
    else:
        st.success(f"✅ Low Risk of Heart Disease\n\nRisk Score: {risk:.2f}%")

# -----------------------
# FOOTER
# -----------------------

st.markdown("---")
st.caption("Model: Logistic Regression | Built with Streamlit")