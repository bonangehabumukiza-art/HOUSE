
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import glob

# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------
st.set_page_config(
    page_title="Rwanda House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

FOLDER = r"C:\Users\user\Desktop\HOUSE"
MODEL_PATH = os.path.join(FOLDER, "house_price_model.joblib")
METRICS_PATH = os.path.join(FOLDER, "metrics.json")

FEATURES = [
    "Area_m2",
    "Bedrooms",
    "Bathrooms",
    "House_Age_Years",
    "Distance_to_City_km",
    "Parking_Spaces",
    "Neighborhood"
]

# ---------------------------------
# LOAD MODEL AND METRICS
# ---------------------------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_metrics():
    with open(METRICS_PATH, "r") as file:
        return json.load(file)

model = load_model()
metrics = load_metrics()

# ---------------------------------
# SIDEBAR
# ---------------------------------
st.sidebar.title("🏠 Rwanda Property AI")
st.sidebar.caption("Machine Learning House Price Estimation")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Predict House Price",
        "Batch Prediction",
        "About Model"
    ]
)

st.sidebar.divider()
st.sidebar.info("Rwanda House Price Prediction System")

# ---------------------------------
# LOAD DATASET
# ---------------------------------
csv_files = glob.glob(os.path.join(FOLDER, "*.csv"))

df = None

if csv_files:
    try:
        df = pd.read_csv(csv_files[0])
    except Exception:
        df = None

# ---------------------------------
# OVERVIEW
# ---------------------------------
if page == "Overview":

    st.title("Rwanda House Price Prediction Dashboard")
    st.write(
        "Analyze housing information and estimate property "
        "prices using a trained machine learning model."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Training Records", metrics["Training_Rows"])
    c2.metric("Testing Records", metrics["Testing_Rows"])
    c3.metric("MAE", f'{metrics["MAE"]:.2f} M RWF')
    c4.metric("R² Score", f'{metrics["R2"]:.3f}')

    st.divider()

    st.subheader("Model Performance")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Root Mean Squared Error",
                  f'{metrics["RMSE"]:.2f} Million RWF')

    with col2:
        st.metric("R² Score",
                  f'{metrics["R2"] * 100:.2f}%')

    if df is not None:
        st.subheader("Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)

        if "House_Price_Million_RWF" in df.columns:
            st.subheader("House Price Distribution")
            prices = pd.to_numeric(
                df["House_Price_Million_RWF"],
                errors="coerce"
            ).dropna()

            st.bar_chart(
                prices.value_counts(bins=15).sort_index()
            )
    else:
        st.warning("No CSV dataset was found in the project folder.")

# ---------------------------------
# SINGLE HOUSE PREDICTION
# ---------------------------------
elif page == "Predict House Price":

    st.title("Predict House Price")
    st.write("Enter property details to estimate its market price.")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            area = st.number_input(
                "House Area (m²)", min_value=1.0, value=120.0
            )
            bedrooms = st.number_input(
                "Bedrooms", min_value=0, value=3
            )
            bathrooms = st.number_input(
                "Bathrooms", min_value=0, value=2
            )
            age = st.number_input(
                "House Age (Years)", min_value=0, value=5
            )

        with col2:
            distance = st.number_input(
                "Distance to City (km)", min_value=0.0, value=5.0
            )
            parking = st.number_input(
                "Parking Spaces", min_value=0, value=1
            )

            neighborhood = st.text_input(
                "Neighborhood", value="Gasabo"
            )

        submitted = st.form_submit_button(
            "Estimate House Price",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame([{
            "Area_m2": area,
            "Bedrooms": bedrooms,
            "Bathrooms": bathrooms,
            "House_Age_Years": age,
            "Distance_to_City_km": distance,
            "Parking_Spaces": parking,
            "Neighborhood": neighborhood
        }])

        prediction = model.predict(input_data)[0]

        st.success("House price estimation completed!")

        st.metric(
            "Estimated House Price",
            f"{prediction:,.2f} Million RWF"
        )

        st.caption(
            "This is a machine learning estimate, not an official property valuation."
        )

# ---------------------------------
# BATCH PREDICTION
# ---------------------------------
elif page == "Batch Prediction":

    st.title("Batch House Price Prediction")
    st.write("Upload a CSV file containing multiple properties.")

    uploaded_file = st.file_uploader(
        "Upload property CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        batch_df = pd.read_csv(uploaded_file)

        missing = [col for col in FEATURES if col not in batch_df.columns]

        if missing:
            st.error("Missing required columns: " + ", ".join(missing))
        else:
            predictions = model.predict(batch_df[FEATURES])

            result = batch_df.copy()
            result["Predicted_Price_Million_RWF"] = predictions

            st.subheader("Prediction Results")
            st.dataframe(result, use_container_width=True)

            csv = result.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Prediction Results",
                data=csv,
                file_name="rwanda_house_price_predictions.csv",
                mime="text/csv"
            )

# ---------------------------------
# ABOUT MODEL
# ---------------------------------
elif page == "About Model":

    st.title("About the Machine Learning Model")

    st.write("""
    This system uses a Linear Regression model to estimate
    house prices in Rwanda.

    **Input variables:**
    - House area
    - Number of bedrooms
    - Number of bathrooms
    - House age
    - Distance to city
    - Parking spaces
    - Neighborhood

    **Target variable:**
    House Price in Million RWF.
    """)

    st.subheader("Model Evaluation")

    st.write(f'MAE: {metrics["MAE"]:.3f}')
    st.write(f'RMSE: {metrics["RMSE"]:.3f}')
    st.write(f'R² Score: {metrics["R2"]:.4f}')

    st.info(
        "Prediction quality depends on the size, accuracy, "
        "and representativeness of the training dataset."
    )
