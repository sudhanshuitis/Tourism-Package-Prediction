import os
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Wellness Tourism Package Prediction",
    page_icon="🌿",
    layout="centered",
)

# Load the trained model committed to tourism_project/deployment/
MODEL_PATH = os.path.join(os.path.dirname(__file__), "best_tourism_model_v1.joblib")
model = joblib.load(MODEL_PATH)

st.title("🌿 Wellness Tourism Package Purchase Prediction")
st.write(
    "Enter customer details and sales interaction metrics below to predict "
    "whether the customer will purchase the **Wellness Tourism Package**."
)

col1, col2 = st.columns(2)

with col1:
    Age = st.number_input("Age", min_value=18, max_value=80, value=36)
    TypeofContact = st.selectbox("Type of Contact", ["Self Enquiry", "Company Invited"])
    CityTier = st.selectbox("City Tier", [1, 2, 3])
    Occupation = st.selectbox(
        "Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"]
    )
    Gender = st.selectbox("Gender", ["Female", "Male"])
    MaritalStatus = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
    Designation = st.selectbox(
        "Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"]
    )
    MonthlyIncome = st.number_input(
        "Monthly Income", min_value=1000.0, max_value=200000.0, value=22500.0, step=500.0
    )
    Passport = st.selectbox(
        "Valid Passport", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No"
    )

with col2:
    OwnCar = st.selectbox(
        "Owns a Car", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No"
    )
    NumberOfPersonVisiting = st.number_input(
        "Number of Persons Visiting", min_value=1, max_value=10, value=3
    )
    NumberOfChildrenVisiting = st.number_input(
        "Children Visiting (Below Age 5)", min_value=0, max_value=5, value=1
    )
    PreferredPropertyStar = st.selectbox("Preferred Hotel Star Rating", [3.0, 4.0, 5.0])
    NumberOfTrips = st.number_input(
        "Annual Number of Trips", min_value=1.0, max_value=30.0, value=3.0
    )
    ProductPitched = st.selectbox(
        "Product Pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"]
    )
    PitchSatisfactionScore = st.selectbox(
        "Pitch Satisfaction Score", [1, 2, 3, 4, 5], index=2
    )
    NumberOfFollowups = st.number_input(
        "Number of Follow-ups", min_value=1.0, max_value=10.0, value=4.0
    )
    DurationOfPitch = st.number_input(
        "Duration of Pitch (minutes)", min_value=1.0, max_value=150.0, value=15.0
    )

# Assemble user inputs into a DataFrame matching the training feature names
input_data = pd.DataFrame([
    {
        "Age": Age,
        "TypeofContact": TypeofContact,
        "CityTier": CityTier,
        "DurationOfPitch": DurationOfPitch,
        "Occupation": Occupation,
        "Gender": Gender,
        "NumberOfPersonVisiting": NumberOfPersonVisiting,
        "NumberOfFollowups": NumberOfFollowups,
        "ProductPitched": ProductPitched,
        "PreferredPropertyStar": PreferredPropertyStar,
        "MaritalStatus": MaritalStatus,
        "NumberOfTrips": NumberOfTrips,
        "Passport": Passport,
        "PitchSatisfactionScore": PitchSatisfactionScore,
        "OwnCar": OwnCar,
        "NumberOfChildrenVisiting": NumberOfChildrenVisiting,
        "Designation": Designation,
        "MonthlyIncome": MonthlyIncome,
    }
])

if st.button("Predict", type="primary"):
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result")
    if prediction == 1:
        st.success(
            f"**Likely to Purchase (1: Yes)** — Purchase Probability: **{probability:.1%}**"
        )
    else:
        st.warning(
            f"**Unlikely to Purchase (0: No)** — Purchase Probability: **{probability:.1%}**"
        )
