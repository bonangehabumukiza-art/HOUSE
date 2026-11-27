from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="Rwanda House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "house_price_model.joblib"
METRICS_PATH = BASE_DIR / "metrics.json"
DATA_PATH = BASE_DIR / "house_price_prediction_dataset.csv"

FEATURES = [
    "Area_m2",
    "Bedrooms",
    "Bathrooms",
    "House_Age_Years",
    "Distance_to_City_km",
    "Parking_Spaces",
    "Neighborhood",
]
TARGET = "House_Price_Million_RWF"


# --------------------------------------------------
# LOAD PROJECT FILES
# --------------------------------------------------
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH.name}. "
            "Upload house_price_model.joblib to the repository root."
        )
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    if not METRICS_PATH.exists():
        return {}
    with METRICS_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_dataset():
    if not DATA_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(DATA_PATH)


def metric_value(metrics, key, suffix=""):
    value = metrics.get(key)
    if value is None:
        return "N/A"
    try:
        return f"{float(value):,.3f}{suffix}"
    except (TypeError, ValueError):
        return str(value)


# Load the model separately so an incompatible saved model gives a useful
# message instead of a long, unexplained Streamlit traceback.
try:
    model = load_model()
    model_error = None
except Exception as exc:
    model = None
    model_error = str(exc)

try:
    metrics = load_metrics()
except Exception as exc:
    metrics = {}
    st.warning(f"Could not read metrics.json: {exc}")

try:
    df = load_dataset()
except Exception as exc:
    df = pd.DataFrame()
    st.warning(f"Could not read the dataset: {exc}")


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
st.sidebar.title("🏠 Rwanda Property AI")
st.sidebar.caption("Machine Learning House Price Estimation")
page = st.sidebar.radio(
    "NAVIGATION",
    ["Overview", "Predict House Price", "Batch Prediction", "About Model"]
)
st.sidebar.divider()
st.sidebar.info("Rwanda House Price Prediction System")

if model_error:
    st.error(
        "The trained model could not be loaded. Check that "
        "house_price_model.joblib is in the repository root and that the "
        "scikit-learn version used to train it is compatible with the "
        "version installed by requirements.txt."
    )
    with st.expander("Technical details"):
        st.code(model_error)


# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------
if page == "Overview":
    st.title("Rwanda House Price Prediction Dashboard")
    st.write(
        "Explore housing data and estimate property prices using a trained "
        "machine learning model."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Training Records", metrics.get("Training_Rows", "N/A"))
    c2.metric("Testing Records", metrics.get("Testing_Rows", "N/A"))
    c3.metric("MAE", metric_value(metrics, "MAE", " M RWF"))
    c4.metric("R² Score", metric_value(metrics, "R2"))

    st.divider()
    left, right = st.columns(2)
    left.metric("RMSE", metric_value(metrics, "RMSE", " M RWF"))
    r2 = metrics.get("R2")
    right.metric(
        "R² Percentage",
        f"{float(r2) * 100:.2f}%" if isinstance(r2, (int, float)) else "N/A"
    )

    if not df.empty:
        st.subheader("Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)

        if TARGET in df.columns:
            prices = pd.to_numeric(df[TARGET], errors="coerce").dropna()
            if not prices.empty:
                st.subheader("House Price Distribution")
                st.histogram = None
                st.bar_chart(prices.value_counts(bins=15).sort_index())
    else:
        st.info("Dataset file not found. Add house_price_prediction_dataset.csv to the repository root.")


# --------------------------------------------------
# SINGLE HOUSE PREDICTION
# --------------------------------------------------
elif page == "Predict House Price":
    st.title("Predict House Price")
    st.write("Enter the property details to estimate its price.")

    if model is None:
        st.warning("Prediction is unavailable until the model loads successfully.")
    else:
        if not df.empty and "Neighborhood" in df.columns:
            neighborhoods = sorted(
                df["Neighborhood"].dropna().astype(str).unique().tolist()
            )
        else:
            neighborhoods = ["Gasabo", "Kicukiro", "Nyarugenge", "Huye", "Musanze", "Kigali City"]

        with st.form("prediction_form"):
            col1, col2 = st.columns(2)

            with col1:
                area = st.number_input("House Area (m²)", min_value=1.0, value=120.0, step=1.0)
                bedrooms = st.number_input("Bedrooms", min_value=0, value=3, step=1)
                bathrooms = st.number_input("Bathrooms", min_value=0, value=2, step=1)
                age = st.number_input("House Age (Years)", min_value=0, value=5, step=1)

            with col2:
                distance = st.number_input("Distance to City (km)", min_value=0.0, value=5.0, step=0.5)
                parking = st.number_input("Parking Spaces", min_value=0, value=1, step=1)
                neighborhood = st.selectbox("Neighborhood", neighborhoods)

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
                "Neighborhood": neighborhood,
            }], columns=FEATURES)

            try:
                prediction = float(np.asarray(model.predict(input_data)).ravel()[0])
                st.success("House price estimation completed.")
                st.metric("Estimated House Price", f"{prediction:,.2f} Million RWF")
                st.caption(
                    "This is a machine-learning estimate, not an official property valuation. "
                    "Accuracy depends on the quality and representativeness of the training data."
                )
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")


# --------------------------------------------------
# BATCH PREDICTION
# --------------------------------------------------
elif page == "Batch Prediction":
    st.title("Batch House Price Prediction")
    st.write("Upload a CSV file containing several properties.")

    if model is None:
        st.warning("Batch prediction is unavailable until the model loads successfully.")
    else:
        uploaded_file = st.file_uploader("Upload property CSV file", type=["csv"])

        if uploaded_file is not None:
            try:
                batch_df = pd.read_csv(uploaded_file)
                missing = [column for column in FEATURES if column not in batch_df.columns]

                if missing:
                    st.error("Missing required columns: " + ", ".join(missing))
                    st.caption("Required columns: " + ", ".join(FEATURES))
                elif batch_df.empty:
                    st.warning("The uploaded CSV contains no records.")
                else:
                    predictions = model.predict(batch_df[FEATURES])
                    result = batch_df.copy()
                    result["Predicted_Price_Million_RWF"] = np.asarray(predictions).ravel()

                    st.subheader("Prediction Results")
                    st.dataframe(result, use_container_width=True)

                    csv_data = result.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "Download Prediction Results",
                        data=csv_data,
                        file_name="rwanda_house_price_predictions.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
            except Exception as exc:
                st.error(f"Could not process the uploaded CSV: {exc}")


# --------------------------------------------------
# ABOUT THE MODEL
# --------------------------------------------------
elif page == "About Model":
    st.title("About the Machine Learning Model")
    st.write(
        "This dashboard uses a trained Linear Regression pipeline to estimate "
        "house prices in Rwanda."
    )

    st.subheader("Input Variables")
    st.write(
        "- House area (m²)\n"
        "- Number of bedrooms\n"
        "- Number of bathrooms\n"
        "- House age\n"
        "- Distance to city\n"
        "- Parking spaces\n"
        "- Neighborhood"
    )
    st.subheader("Target Variable")
    st.write("House price in Million RWF.")

    st.subheader("Model Evaluation")
    st.write(f"MAE: {metric_value(metrics, 'MAE')} Million RWF")
    st.write(f"RMSE: {metric_value(metrics, 'RMSE')} Million RWF")
    st.write(f"R² Score: {metric_value(metrics, 'R2')}")

    if isinstance(metrics.get("R2"), (int, float)) and metrics["R2"] < 0.5:
        st.warning(
            "The current R² score is low. The model needs further evaluation "
            "and improvement before its predictions should be relied upon."
        )

    st.info(
        "Prediction quality depends on the size, accuracy, and "
        "representativeness of the training dataset."
    )
