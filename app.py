import streamlit as st
import joblib
import numpy as np

# Load model and scaler
model = joblib.load("wine_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Wine Prediction App")

# User Inputs
alcohol = st.number_input("Alcohol")
malic_acid = st.number_input("Malic Acid")
ash = st.number_input("Ash")
alcalinity = st.number_input("Alcalinity")
magnesium = st.number_input("Magnesium")
total_phenols = st.number_input("Total Phenols")
flavanoids = st.number_input("Flavanoids")
nonflavanoid = st.number_input("Nonflavanoid Phenols")
proanthocyanins = st.number_input("Proanthocyanins")
color_intensity = st.number_input("Color Intensity")
hue = st.number_input("Hue")
od280 = st.number_input("OD280/OD315")
proline = st.number_input("Proline")

# Add remaining features...

if st.button("Predict"):

    # Example input
    features = np.array([[alcohol, malic_acid,ash, alcalinity, magnesium, total_phenols,
                           flavanoids, nonflavanoid, proanthocyanins, color_intensity, hue, od280, proline]])

    # Scale input
    features = scaler.transform(features)

    # Predict
    prediction = model.predict(features)

    st.success(f"Predicted Wine Class: {prediction[0]}")