import streamlit as st
import pandas as pd
import numpy as np
import pickle

# -----------------------------
# Load trained model & scaler
# -----------------------------
scaler = pickle.load(open("scaler_model.sav", "rb"))
model = pickle.load(open("finalized_RFmodel.sav", "rb"))

# -----------------------------
# Page configuration
# -----------------------------
st.set_page_config(
    page_title="Wine Quality Prediction",
    page_icon="🍷",
    layout="centered"
)

# -----------------------------
# Title
# -----------------------------
st.title("🍷 Wine Quality Prediction")
st.write(
    "This app predicts the **quality of red wine** using a "
    "**Random Forest Regression model** trained on physicochemical features."
)

st.divider()

# -----------------------------
# Sidebar Inputs
# -----------------------------
st.sidebar.header("🔧 Enter Wine Features")

fixed_acidity = st.sidebar.slider("Fixed Acidity", 4.0, 16.0, 7.4)
volatile_acidity = st.sidebar.slider("Volatile Acidity", 0.1, 1.6, 0.70)
citric_acid = st.sidebar.slider("Citric Acid", 0.0, 1.0, 0.00)
residual_sugar = st.sidebar.slider("Residual Sugar (log)", 0.0, 3.0, 0.65)
chlorides = st.sidebar.slider("Chlorides (log)", -5.0, 1.0, -2.30)
free_sulfur_dioxide = st.sidebar.slider("Free Sulfur Dioxide (log)", 0.0, 5.0, 0.56)
total_sulfur_dioxide = st.sidebar.slider("Total Sulfur Dioxide (log)", 0.0, 6.0, 4.50)
density = st.sidebar.slider("Density", 0.990, 1.005, 1.000)
pH = st.sidebar.slider("pH", 2.5, 4.5, 3.30)
sulphates = st.sidebar.slider("Sulphates (log)", -3.0, 3.0, 1.90)
alcohol = st.sidebar.slider("Alcohol", 8.0, 15.0, 10.5)

# -----------------------------
# Input DataFrame
# -----------------------------
input_data = pd.DataFrame({
    "fixed acidity": [fixed_acidity],
    "volatile acidity": [volatile_acidity],
    "citric acid": [citric_acid],
    "residual sugar": [residual_sugar],
    "chlorides": [chlorides],
    "free sulfur dioxide": [free_sulfur_dioxide],
    "total sulfur dioxide": [total_sulfur_dioxide],
    "density": [density],
    "pH": [pH],
    "sulphates": [sulphates],
    "alcohol": [alcohol]
})

st.subheader("📊 Input Values")
st.dataframe(input_data)

# -----------------------------
# Prediction
# -----------------------------
if st.button("🍷 Predict Wine Quality"):
    # Scale input
    input_scaled = scaler.transform(input_data)

    # Predict
    prediction = model.predict(input_scaled)
    predicted_quality = int(round(prediction[0]))

    st.success(f"✅ Predicted Wine Quality: **{predicted_quality}**")

    if predicted_quality >= 7:
        st.markdown("🟢 **High Quality Wine**")
    elif predicted_quality >= 5:
        st.markdown("🟡 **Average Quality Wine**")
    else:
        st.markdown("🔴 **Low Quality Wine**")

# -----------------------------
# Footer
# -----------------------------
st.divider()
st.markdown(
    "**Project:** Wine Quality Prediction  \n"
    "**Model:** Random Forest Regression  \n"
    "**Developed by:** Ranjitha"
)
