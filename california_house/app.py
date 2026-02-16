import streamlit as st
import pickle
import numpy as np

# Load trained model
with open("califo.pkl", "rb") as f:
    model = pickle.load(f)

st.set_page_config(page_title="California House Price Predictor", layout="centered")

st.title("🏠 California House Price Prediction")
st.write("Predict median house value using a Random Forest model")

# Input fields
MedInc = st.number_input("Median Income", min_value=0.0, step=0.1)
HouseAge = st.number_input("House Age", min_value=1.0, step=1.0)
AveRooms = st.number_input("Average Rooms", min_value=1.0, step=0.1)
Population = st.number_input("Population", min_value=1.0, step=10.0)
AveOccup = st.number_input("Average Occupancy", min_value=0.5, step=0.1)
Latitude = st.number_input("Latitude", format="%.4f")


# Predict button
if st.button("Predict House Price"):
    input_data = np.array([[MedInc, HouseAge, AveRooms,
                             Population, AveOccup, Latitude]])

    prediction = model.predict(input_data)[0]

    st.success(f"🏡 Predicted Median House Value: {prediction:.2f}")
    st.caption("Note: Value is in the same scale as the dataset (≈ $100,000 units)")


