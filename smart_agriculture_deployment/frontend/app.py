from __future__ import annotations

import os
from typing import Any

import pandas as pd
import requests
import streamlit as st


API_URL = os.getenv("SMART_AGRI_API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(
    page_title="Smart Agriculture Predictor",
    page_icon="SA",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        :root {
            --leaf: #2f7d32;
            --leaf-dark: #1b5e20;
            --mint: #eef8ef;
            --field: #f7fbf4;
            --soil: #7a5c38;
            --text: #1e2a20;
            --muted-text: #4c5f4d;
            --input-bg: #ffffff;
            --input-border: #8fa390;
        }
        .stApp {
            background:
                linear-gradient(180deg, rgba(238, 248, 239, 0.95), rgba(247, 251, 244, 1));
            color: var(--text);
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #1b5e20 0%, #2f7d32 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.25);
        }
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] div {
            color: #f7fff7;
        }
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
            color: #d8f3dc;
        }
        [data-testid="stSidebar"] [role="radiogroup"] label {
            background: rgba(255, 255, 255, 0.12);
            border-radius: 6px;
            padding: 0.25rem 0.4rem;
        }
        h1, h2, h3 {
            color: var(--leaf-dark);
            letter-spacing: 0;
        }
        p, label, span, div {
            color: var(--text);
        }
        [data-testid="stForm"] label,
        [data-testid="stForm"] [data-testid="stWidgetLabel"],
        [data-testid="stForm"] [data-testid="stWidgetLabel"] p {
            color: var(--text);
            font-weight: 700;
        }
        [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
        [data-testid="stNumberInput"] input {
            background-color: var(--input-bg);
            color: var(--text);
            border: 1px solid var(--input-border);
            border-radius: 6px;
            box-shadow: none;
        }
        [data-testid="stSelectbox"] div[data-baseweb="select"] > div:hover,
        [data-testid="stNumberInput"] input:hover {
            border-color: var(--leaf);
        }
        [data-testid="stSelectbox"] div[data-baseweb="select"] > div:focus-within,
        [data-testid="stNumberInput"] input:focus {
            border-color: var(--leaf-dark);
            box-shadow: 0 0 0 2px rgba(47, 125, 50, 0.18);
        }
        [data-testid="stSelectbox"] div[data-baseweb="select"] span,
        [data-testid="stSelectbox"] div[data-baseweb="select"] svg,
        [data-testid="stNumberInput"] button,
        [data-testid="stNumberInput"] button svg {
            color: var(--text);
            fill: var(--text);
        }
        [data-testid="stNumberInput"] button {
            background-color: #eef6ee;
            border-color: var(--input-border);
        }
        [data-testid="stNumberInput"] button:hover {
            background-color: #dfeee0;
            border-color: var(--leaf);
        }
        [data-baseweb="popover"] ul,
        [data-baseweb="popover"] li {
            background-color: #ffffff;
            color: var(--text);
        }
        [data-baseweb="popover"] li:hover,
        [data-baseweb="popover"] li[aria-selected="true"] {
            background-color: #e7f4e8;
            color: var(--leaf-dark);
        }
        .hero {
            padding: 1.25rem 0 0.75rem 0;
            border-bottom: 1px solid rgba(47, 125, 50, 0.16);
            margin-bottom: 1rem;
        }
        .hero p {
            color: var(--muted-text);
            font-weight: 500;
        }
        .metric-card {
            background: rgba(255, 255, 255, 0.72);
            border: 1px solid rgba(47, 125, 50, 0.16);
            border-radius: 8px;
            padding: 1rem;
        }
        div.stButton > button, div.stDownloadButton > button {
            background: var(--leaf);
            color: white;
            border: 0;
            border-radius: 6px;
            font-weight: 600;
        }
        div.stButton > button:hover, div.stDownloadButton > button:hover {
            background: var(--leaf-dark);
            color: white;
            border: 0;
        }
        [data-testid="stMetricValue"] {
            color: var(--leaf-dark);
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def api_get(path: str) -> Any:
    response = requests.get(f"{API_URL}{path}", timeout=10)
    response.raise_for_status()
    return response.json()


def api_post_json(path: str, payload: dict[str, Any]) -> Any:
    response = requests.post(f"{API_URL}{path}", json=payload, timeout=20)
    if response.status_code >= 400:
        raise requests.HTTPError(format_api_error(response), response=response)
    return response.json()


def format_api_error(response: requests.Response) -> str:
    try:
        detail = response.json().get("detail", response.text)
    except ValueError:
        detail = response.text
    return f"{response.status_code}: {detail}"


@st.cache_data(ttl=60)
def load_metadata() -> dict[str, Any]:
    return api_get("/metadata")


@st.cache_data(ttl=300)
def load_feature_importance() -> pd.DataFrame:
    data = api_get("/feature_importance")
    return pd.DataFrame(data)


def show_prediction(result: dict[str, Any]) -> None:
    confidence_percent = result["confidence"] * 100
    col1, col2, col3 = st.columns(3)
    col1.metric("Prediction", result["label"])
    col2.metric("Confidence", f"{confidence_percent:.1f}%")
    col3.metric("Class", result["prediction"])

    probabilities = pd.DataFrame(
        [
            {"Outcome": label, "Probability": probability}
            for label, probability in result["probabilities"].items()
        ]
    )
    st.bar_chart(probabilities.set_index("Outcome"))


def build_payload(categories: dict[str, dict[str, int]]) -> dict[str, Any]:
    crop = st.selectbox("Crop Type", list(categories["Crop_Type"].keys()))
    soil = st.selectbox("Soil Type", list(categories["Soil_Type"].keys()))
    irrigation = st.selectbox("Irrigation Type", list(categories["Irrigation_Type"].keys()))
    pesticide = st.selectbox("Pesticide Used", list(categories["Pesticide_Used"].keys()))

    left, middle, right = st.columns(3)
    with left:
        temperature = st.number_input("Temperature (C)", -10.0, 60.0, 28.0, 0.5)
        rainfall = st.number_input("Rainfall (mm)", 0.0, 1000.0, 150.0, 1.0)
        nitrogen = st.number_input("Nitrogen Level", 0.0, 500.0, 55.0, 1.0)
    with middle:
        humidity = st.number_input("Humidity (%)", 0.0, 100.0, 70.0, 1.0)
        soil_moisture = st.number_input("Soil Moisture (%)", 0.0, 100.0, 45.0, 1.0)
        phosphorus = st.number_input("Phosphorus Level", 0.0, 500.0, 45.0, 1.0)
    with right:
        ph_level = st.number_input("pH Level", 0.0, 14.0, 6.5, 0.1)
        potassium = st.number_input("Potassium Level", 0.0, 500.0, 50.0, 1.0)
        previous_yield = st.number_input("Previous Yield (MT)", 0.0, 100.0, 5.0, 0.1)

    return {
        "Crop_Type": categories["Crop_Type"][crop],
        "Soil_Type": categories["Soil_Type"][soil],
        "Temperature": temperature,
        "Humidity": humidity,
        "Rainfall": rainfall,
        "Soil_Moisture": soil_moisture,
        "pH_Level": ph_level,
        "Nitrogen_Level": nitrogen,
        "Phosphorus_Level": phosphorus,
        "Potassium_Level": potassium,
        "Irrigation_Type": categories["Irrigation_Type"][irrigation],
        "Pesticide_Used": categories["Pesticide_Used"][pesticide],
        "Previous_Yield_MT": previous_yield,
        "NPK_Total": nitrogen + phosphorus + potassium,
        "Temp_Humidity_Index": temperature * humidity,
    }


st.markdown(
    """
    <div class="hero">
        <h1>Smart Agriculture Pest & Disease Predictor</h1>
        <p>Deployable crop-risk predictions from the trained machine learning model.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Smart Agriculture")
    mode = st.radio("Prediction mode", ["Manual prediction", "Upload CSV"])
    st.caption(f"Backend: {API_URL}")
    try:
        health = api_get("/health")
        st.success(f"API ready: {health['feature_count']} features")
    except requests.RequestException:
        st.error("Backend API is not reachable")

try:
    metadata = load_metadata()
except requests.RequestException as exc:
    st.error(f"Could not load API metadata. Start FastAPI first. Details: {exc}")
    st.stop()

if mode == "Manual prediction":
    st.subheader("Manual Prediction Form")
    with st.form("manual_prediction_form"):
        payload = build_payload(metadata["categories"])
        submitted = st.form_submit_button("Predict Risk")

    if submitted:
        try:
            prediction = api_post_json("/predict", payload)
            st.success("Prediction generated")
            show_prediction(prediction)
        except requests.RequestException as exc:
            st.error(f"Prediction failed: {exc}")

else:
    st.subheader("Batch Prediction from CSV")
    st.write("Upload a CSV containing the model feature columns. Category columns may use labels or numeric IDs.")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded_file:
        input_df = pd.read_csv(uploaded_file)
        st.dataframe(input_df.head(20), use_container_width=True)

        if st.button("Generate Batch Predictions"):
            try:
                uploaded_file.seek(0)
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "text/csv")}
                response = requests.post(f"{API_URL}/predict_csv", files=files, timeout=60)
                if response.status_code >= 400:
                    raise requests.HTTPError(format_api_error(response), response=response)

                predictions_df = pd.DataFrame(response.json()).drop(columns=["row"])
                output_df = pd.concat([input_df.reset_index(drop=True), predictions_df], axis=1)
                st.success(f"Generated predictions for {len(output_df)} records")
                st.dataframe(output_df, use_container_width=True)
                st.download_button(
                    "Download Prediction Results",
                    data=output_df.to_csv(index=False).encode("utf-8"),
                    file_name="smart_agriculture_predictions.csv",
                    mime="text/csv",
                )
            except requests.RequestException as exc:
                st.error(f"Batch prediction failed: {exc}")
            except pd.errors.ParserError as exc:
                st.error(f"Could not parse CSV: {exc}")

st.subheader("Feature Importance")
try:
    importance_df = load_feature_importance()
    top_features = importance_df.head(15).set_index("feature")
    st.bar_chart(top_features)
    with st.expander("View importance values"):
        st.dataframe(importance_df, use_container_width=True)
except requests.RequestException as exc:
    st.warning(f"Feature importance is unavailable: {exc}")
