import streamlit as st
import numpy as np
import joblib

# Load model and encoders
model = joblib.load("model.sav")
le_gender = joblib.load("gender_encoder.sav")
le_geo = joblib.load("geo_encoder.sav")

st.title("💳 Bank Customer Churn Prediction (Linear Regression)")

# User inputs
credit_score = st.number_input("Credit Score", min_value=300, max_value=900, value=600)
geography = st.selectbox("Geography", le_geo.classes_)
gender = st.selectbox("Gender", le_gender.classes_)
age = st.number_input("Age", min_value=18, max_value=100, value=30)
tenure = st.number_input("Tenure (Years)", min_value=0, max_value=20, value=5)
balance = st.number_input("Account Balance", min_value=0.0, value=50000.0, step=1000.0)
num_products = st.number_input("Number of Products", min_value=1, max_value=5, value=1)
has_card = st.selectbox("Has Credit Card", [0, 1])
is_active = st.selectbox("Is Active Member", [0, 1])
salary = st.number_input("Estimated Salary", min_value=0.0, value=50000.0, step=1000.0)

# Convert categorical inputs
geo_encoded = le_geo.transform([geography])[0]
gender_encoded = le_gender.transform([gender])[0]

# Make prediction
features = np.array([[credit_score, geo_encoded, gender_encoded, age, tenure,
                      balance, num_products, has_card, is_active, salary]])

prediction = model.predict(features)[0]

st.subheader("🔮 Prediction")
st.write(f"Churn Probability (approx): **{prediction:.2f}**")
if prediction >= 0.5:
    st.error("⚠️ This customer is likely to churn.")
else:
    st.success("✅ This customer is likely to stay.")
