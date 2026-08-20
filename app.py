"""
Housing Price Predictor - Streamlit App
=========================================
Run locally with:
    streamlit run app.py

Requires: housing_data.csv and housing_price_pipeline.joblib in the same folder.
On first run, it trains the pipeline and caches it. Enter house details in
the sidebar to get an instant price prediction.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

st.set_page_config(page_title="Housing Price Predictor", page_icon="🏠", layout="wide")


# ----------------------------------------------------------------------
# Load data & load the ALREADY-TRAINED pipeline from disk (no retraining)
# ----------------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("housing_data.csv")
    return df


@st.cache_resource
def load_pipeline():
    # Loads the pipeline you already trained and saved earlier with joblib.dump()
    pipeline = joblib.load("housing_price_pipeline.joblib")
    return pipeline


def evaluate_pipeline(pipeline, df):
    feature_cols = ["sqft", "bedrooms", "bathrooms", "age", "dist_to_city"]
    target_col = "price"

    X = df[feature_cols].values
    y = df[target_col].values

    # Same split settings used during original training, so the test set matches
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    y_pred = pipeline.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    return {"mse": mse, "rmse": rmse, "r2": r2}, (X_test, y_test, y_pred)


# ----------------------------------------------------------------------
# App layout
# ----------------------------------------------------------------------
st.title("🏠 Housing Price Predictor")
st.caption("Using the pre-trained pipeline from housing_price_pipeline.joblib")

df = load_data()
pipeline = load_pipeline()
metrics, (X_test, y_test, y_pred) = evaluate_pipeline(pipeline, df)

# --- Sidebar: user inputs ---
st.sidebar.header("Enter House Details")
sqft = st.sidebar.slider("Square Footage", 300, 6000, 1800, step=50)
bedrooms = st.sidebar.selectbox("Bedrooms", [1, 2, 3, 4, 5], index=2)
bathrooms = st.sidebar.selectbox("Bathrooms", [1, 2, 3], index=1)
age = st.sidebar.slider("Age of House (years)", 0, 60, 10)
dist_to_city = st.sidebar.slider("Distance to City Center (km)", 0.5, 30.0, 5.0, step=0.5)

predict_btn = st.sidebar.button("Predict Price", type="primary", use_container_width=True)

# --- Main area: two columns ---
col1, col2 = st.columns([1, 1.3])

with col1:
    st.subheader("Prediction")
    if predict_btn:
        new_house = np.array([[sqft, bedrooms, bathrooms, age, dist_to_city]])
        predicted_price = pipeline.predict(new_house)[0]
        st.metric("Predicted Price", f"${predicted_price:,.0f}")

        st.write("**Input summary:**")
        st.table(pd.DataFrame({
            "Feature": ["Sqft", "Bedrooms", "Bathrooms", "Age", "Distance to City"],
            "Value": [sqft, bedrooms, bathrooms, f"{age} yrs", f"{dist_to_city} km"],
        }))
    else:
        st.info("Adjust the sliders on the left and click **Predict Price**.")

    st.subheader("Model Performance (Test Set)")
    m1, m2, m3 = st.columns(3)
    m1.metric("MSE", f"{metrics['mse']:,.0f}")
    m2.metric("RMSE", f"${metrics['rmse']:,.0f}")
    m3.metric("R² Score", f"{metrics['r2']:.4f}")

with col2:
    st.subheader("Actual vs Predicted (Test Set)")
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(y_test, y_pred, alpha=0.5, color="seagreen", edgecolor="k", linewidth=0.3)
    min_v, max_v = y_test.min(), y_test.max()
    ax.plot([min_v, max_v], [min_v, max_v], "r--", label="Perfect prediction")
    ax.set_xlabel("Actual Price")
    ax.set_ylabel("Predicted Price")
    ax.legend()
    st.pyplot(fig)

    if predict_btn:
        st.subheader("Where your prediction falls")
        fig2, ax2 = plt.subplots(figsize=(6, 3))
        ax2.hist(df["price"], bins=30, color="slateblue", alpha=0.6, edgecolor="black")
        ax2.axvline(predicted_price, color="red", linewidth=2.5, label="Your predicted price")
        ax2.set_xlabel("Price")
        ax2.set_ylabel("Number of houses")
        ax2.legend()
        st.pyplot(fig2)

st.divider()
with st.expander("View raw dataset"):
    st.dataframe(df, use_container_width=True)
