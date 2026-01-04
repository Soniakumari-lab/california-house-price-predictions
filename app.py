import streamlit as st
import joblib
import numpy as np
import pandas as pd

# 1. Load trained pipeline + feature names
pipeline, feature_names = joblib.load("house_price_model.pkl")

st.title("🏠 House Price Prediction App")
st.write("Enter house features to predict the house price:")

# 2. User Inputs
MedInc = st.number_input("Median Income", min_value=0.0, step=0.1, value=3.0)
HouseAge = st.number_input("House Age", min_value=0.0, step=1.0, value=20)
AveRooms = st.number_input("Average Rooms", min_value=0.0, step=0.1, value=5.0)
AveBedrms = st.number_input("Average Bedrooms", min_value=0.0, step=0.1, value=1.0)
Population = st.number_input("Population", min_value=0.0, step=1.0, value=1000)
AveOccup = st.number_input("Average Occupancy", min_value=0.0, step=0.1, value=3.0)
Latitude = st.number_input("Latitude", min_value=0.0, step=0.1, value=34.0)
Longitude = st.number_input("Longitude", min_value=-180.0, max_value=180.0, step=0.1, value=-118.0)

# Categorical input for ocean_proximity
ocean_options = ["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"]
ocean_proximity = st.selectbox("Ocean Proximity", ocean_options)

# 3. Prepare Input DataFrame
user_input = pd.DataFrame({
    "MedInc": [MedInc],
    "HouseAge": [HouseAge],
    "AveRooms": [AveRooms],
    "AveBedrms": [AveBedrms],
    "Population": [Population],
    "AveOccup": [AveOccup],
    "Latitude": [Latitude],
    "Longitude": [Longitude],
    "ocean_proximity": [ocean_proximity]
})

# 4. One-hot encode categorical input to match feature names
user_input_encoded = pd.get_dummies(user_input, columns=["ocean_proximity"], drop_first=True)

# 5. Add missing columns with 0 (for categories not selected)
for col in feature_names:
    if col not in user_input_encoded.columns:
        user_input_encoded[col] = 0

# 6. Reorder columns to match training features
user_input_encoded = user_input_encoded[feature_names]

# 7. Predict button
if st.button("Predict House Price"):
    prediction = pipeline.predict(user_input_encoded)
    st.success(f"🏷️ Predicted House Price: ${prediction[0]*100000:.2f}")
