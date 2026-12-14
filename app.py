import streamlit as st
import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from xgboost import XGBRegressor

st.set_page_config(
    page_title="California House Price Predictor",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Styling ----------
st.markdown("""
<style>
    .main { background-color: #f7f9fc; }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; }
    .hero {
        padding: 1.6rem 1.8rem;
        border-radius: 18px;
        background: linear-gradient(120deg, #102a43 0%, #176b87 100%);
        color: white;
        margin-bottom: 1.3rem;
    }
    .hero h1 { color: white; margin-bottom: .35rem; }
    .hero p { color: #e6f4f7; margin-bottom: 0; font-size: 1.03rem; }
    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #e5eaf0;
        padding: 14px 16px;
        border-radius: 12px;
    }
    .note {
        padding: 12px 15px;
        background: #eef6fb;
        border-left: 4px solid #176b87;
        border-radius: 7px;
        color: #243b53;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Training the prediction model for the first time...")
def load_model():
    """
    Reproduces the XGBoost training workflow in the supplied notebook.
    The California Housing dataset is downloaded/cached by scikit-learn
    the first time this app runs.
    """
    data = fetch_california_housing(as_frame=True)
    df = data.frame.copy()
    df.rename(columns={"MedHouseVal": "price"}, inplace=True)

    # Same feature engineering used in the notebook
    df["Bedroom_Ratio"] = df["AveBedrms"] / df["AveRooms"]

    X = df.drop(columns=["price"])
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.33, random_state=42
    )

    model = XGBRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=4,
        random_state=42,
        objective="reg:squarederror",
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    metrics = {
        "r2": r2_score(y_test, predictions),
        "mae": mean_absolute_error(y_test, predictions),
    }

    return model, list(X.columns), df, metrics


try:
    model, feature_columns, training_df, metrics = load_model()
except Exception as exc:
    st.error("The model could not be loaded or trained.")
    st.exception(exc)
    st.info(
        "Check your internet connection for the initial California Housing "
        "dataset download, and confirm that the packages in requirements.txt are installed."
    )
    st.stop()

# ---------- Header ----------
st.markdown("""
<div class="hero">
    <h1>🏡 House Price Prediction</h1>
    <p>Estimate a California property's median house value using a machine-learning model.</p>
</div>
""", unsafe_allow_html=True)

st.write(
    "Enter the property and neighbourhood details below. "
    "The app uses the XGBoost model and the feature engineering from your notebook."
)

# ---------- Model information ----------
m1, m2, m3 = st.columns(3)
m1.metric("Model", "XGBoost Regressor")
m2.metric("Test R² score", f"{metrics['r2']:.4f}")
m3.metric("Test MAE", f"{metrics['mae']:.4f}",
          help="The target is measured in units of $100,000.")

st.divider()

# ---------- Prediction form ----------
st.subheader("Property details")
st.caption("Use the approximate values for the property and its surrounding neighbourhood.")

# Use the dataset's observed ranges to guide input values.
def bounds(column):
    return float(training_df[column].min()), float(training_df[column].max()), float(training_df[column].median())

with st.form("prediction_form"):
    left, right = st.columns(2)

    with left:
        st.markdown("#### Property characteristics")
        med_min, med_max, med_default = bounds("MedInc")
        med_inc = st.number_input(
            "Median income in area (MedInc)",
            min_value=med_min,
            max_value=med_max,
            value=med_default,
            step=0.1,
            help="Dataset measure of median household income, expressed in tens of thousands of US dollars."
        )

        age_min, age_max, age_default = bounds("HouseAge")
        house_age = st.number_input(
            "Median house age (years)",
            min_value=age_min,
            max_value=age_max,
            value=age_default,
            step=1.0
        )

        rooms_min, rooms_max, rooms_default = bounds("AveRooms")
        ave_rooms = st.number_input(
            "Average rooms per household",
            min_value=rooms_min,
            max_value=rooms_max,
            value=rooms_default,
            step=0.1
        )

        bed_min, bed_max, bed_default = bounds("AveBedrms")
        ave_bedrms = st.number_input(
            "Average bedrooms per household",
            min_value=bed_min,
            max_value=bed_max,
            value=bed_default,
            step=0.1
        )

    with right:
        st.markdown("#### Neighbourhood characteristics")
        pop_min, pop_max, pop_default = bounds("Population")
        population = st.number_input(
            "Neighbourhood population",
            min_value=pop_min,
            max_value=pop_max,
            value=pop_default,
            step=10.0
        )

        occup_min, occup_max, occup_default = bounds("AveOccup")
        ave_occup = st.number_input(
            "Average household occupancy",
            min_value=occup_min,
            max_value=occup_max,
            value=occup_default,
            step=0.1
        )

        lat_min, lat_max, lat_default = bounds("Latitude")
        latitude = st.number_input(
            "Latitude",
            min_value=lat_min,
            max_value=lat_max,
            value=lat_default,
            step=0.01,
            format="%.4f"
        )

        lon_min, lon_max, lon_default = bounds("Longitude")
        longitude = st.number_input(
            "Longitude",
            min_value=lon_min,
            max_value=lon_max,
            value=lon_default,
            step=0.01,
            format="%.4f"
        )

    submitted = st.form_submit_button(
        "🔍 Predict House Price",
        type="primary",
        use_container_width=True
    )

if submitted:
    if ave_rooms <= 0:
        st.error("Average rooms must be greater than zero.")
    else:
        bedroom_ratio = ave_bedrms / ave_rooms

        input_data = pd.DataFrame([{
            "MedInc": med_inc,
            "HouseAge": house_age,
            "AveRooms": ave_rooms,
            "AveBedrms": ave_bedrms,
            "Population": population,
            "AveOccup": ave_occup,
            "Latitude": latitude,
            "Longitude": longitude,
            "Bedroom_Ratio": bedroom_ratio,
        }], columns=feature_columns)

        prediction = float(model.predict(input_data)[0])

        # California Housing target is expressed in units of $100,000.
        predicted_usd = prediction * 100_000

        st.divider()
        st.subheader("Prediction result")

        result_col, detail_col = st.columns([1.15, 1])

        with result_col:
            st.metric(
                "Estimated median house value",
                f"${predicted_usd:,.0f}",
                help="Converted from the dataset target, which is measured in units of $100,000."
            )
            st.caption(f"Model output: {prediction:.4f} × $100,000")

        with detail_col:
            st.markdown("**Derived feature used by the model**")
            st.metric("Bedroom ratio", f"{bedroom_ratio:.4f}")
            st.caption("Bedroom_Ratio = AveBedrms / AveRooms")

        st.markdown(
            '<div class="note"><b>How to interpret this result:</b> '
            'This is a model estimate based on the California Housing dataset, '
            'not a live property valuation or a guaranteed selling price.</div>',
            unsafe_allow_html=True
        )

# ---------- About ----------
with st.expander("About this project and its model"):
    st.write("""
    - **Dataset:** California Housing dataset from scikit-learn.
    - **Target:** Median house value, represented in units of $100,000.
    - **Model:** XGBoost Regressor.
    - **Feature engineering:** Bedroom_Ratio = AveBedrms / AveRooms.
    - **Train/test split:** 67% training and 33% testing, with random_state=42.
    - **Model settings:** 100 estimators, learning rate 0.1, maximum depth 4.
    """)
    st.warning(
        "The model is trained when the app first starts. The first run needs "
        "internet access to download the dataset; Streamlit caches the trained "
        "model for subsequent interactions."
    )

st.caption("Built with Python, Streamlit, scikit-learn and XGBoost.")
