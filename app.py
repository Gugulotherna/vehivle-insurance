# Vehicle Price Prediction + Customer Support using Streamlit
# Save this file as app.py and run using: streamlit run app.py

import streamlit as st
import pandas as pd
import numpy as np
import os
import json
from io import StringIO
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

MODEL_PATH = "models/rf_model.joblib"
SUPPORT_LOG = "support_log.json"
os.makedirs("models", exist_ok=True)

st.set_page_config(page_title="Vehicle Price Predictor + Support", layout="wide")

def generate_synthetic_data(n=1000, random_state=42):
    rng = np.random.RandomState(random_state)
    years = rng.randint(2000, 2025, n)
    mileage = rng.randint(500, 300000, n)
    engine_cc = rng.randint(600, 4000, n)
    owners = rng.randint(0, 4, n)
    brands = rng.choice(["Toyota", "Honda", "Ford", "BMW", "Hyundai", "Kia"], n)
    models = rng.choice(["A", "B", "C", "D", "E"], n)
    fuel = rng.choice(["Petrol", "Diesel", "CNG", "Electric"], n)
    transmission = rng.choice(["Manual", "Automatic"], n)

    brand_base = {"Toyota": 8000, "Honda": 7500, "Ford": 6500, "BMW": 25000, "Hyundai": 6000, "Kia": 5500}
    age = 2025 - years
    price = np.array([brand_base[b] for b in brands])
    price = price + (engine_cc * 2) - (mileage * 0.02) - (age * 500) - (owners * 300)
    price += np.where(fuel == "Electric", 5000, 0)
    price += np.where(transmission == "Automatic", 800, 0)
    price = price + rng.normal(0, 1500, n)
    price = np.clip(price, 500, None)

    df = pd.DataFrame({
        "year": years, "mileage": mileage, "engine_cc": engine_cc, "owners": owners,
        "brand": brands, "model": models, "fuel_type": fuel, "transmission": transmission, "price": price.round(2),
    })
    return df

def build_pipeline(cat_features, num_features):
    cat_pipe = OneHotEncoder(handle_unknown="ignore")
    num_pipe = StandardScaler()
    preprocessor = ColumnTransformer([("num", num_pipe, num_features), ("cat", cat_pipe, cat_features)])
    pipe = Pipeline([("preprocessor", preprocessor), ("rf", RandomForestRegressor(n_estimators=100, random_state=42))])
    return pipe

def train_model(df, target="price"):
    features = [c for c in df.columns if c != target]
    num_features = [c for c in features if df[c].dtype in ["int64", "float64"]]
    cat_features = [c for c in features if c not in num_features]
    X_train, X_test, y_train, y_test = train_test_split(df[features], df[target], test_size=0.2, random_state=42)
    pipe = build_pipeline(cat_features, num_features)
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    joblib.dump({"pipeline": pipe, "num_features": num_features, "cat_features": cat_features}, MODEL_PATH)
    return {"mae": mae, "r2": r2, "model": pipe}

def load_model():
    if os.path.exists(MODEL_PATH):
        data = joblib.load(MODEL_PATH)
        return data["pipeline"], data.get("num_features", []), data.get("cat_features", [])
    return None, [], []

def load_support_log():
    if os.path.exists(SUPPORT_LOG):
        with open(SUPPORT_LOG, "r") as f:
            return json.load(f)
    return []

def save_support_log(logs):
    with open(SUPPORT_LOG, "w") as f:
        json.dump(logs, f, indent=2)

PAGES = ["Home", "Data", "Train & Evaluate", "Predict", "Customer Support", "About"]
page = st.sidebar.selectbox("Navigation", PAGES)

if "df" not in st.session_state:
    st.session_state.df = None
if "model_info" not in st.session_state:
    st.session_state.model_info = None
if "support" not in st.session_state:
    st.session_state.support = load_support_log()

if page == "Home":
    st.title("🚗 Vehicle Price Prediction — Streamlit")
    st.info("Use the sidebar to navigate between pages.")

elif page == "Data":
    st.header("Upload or Generate Data")
    uploaded = st.file_uploader("Upload CSV with price column", type=["csv"])
    if uploaded:
        st.session_state.df = pd.read_csv(uploaded)
        st.success("Data loaded!")
        st.dataframe(st.session_state.df.head())
    if st.button("Generate Synthetic Data"):
        st.session_state.df = generate_synthetic_data()
        st.dataframe(st.session_state.df.head())

elif page == "Train & Evaluate":
    if st.session_state.df is None:
        st.warning("No dataset found. Upload or generate one first.")
    else:
        if st.button("Train Model"):
            result = train_model(st.session_state.df)
            st.success(f"Model trained! MAE: {result['mae']:.2f}, R2: {result['r2']:.3f}")

elif page == "Predict":
    model, num_feat, cat_feat = load_model()
    if model is None:
        st.warning("Train a model first.")
    else:
        st.subheader("Single Prediction")
        year = st.number_input("Year", 2000, 2025, 2015)
        mileage = st.number_input("Mileage", 0, 300000, 50000)
        engine_cc = st.number_input("Engine CC", 600, 4000, 1400)
        owners = st.number_input("Owners", 0, 10, 1)
        brand = st.selectbox("Brand", ["Toyota","Honda","Ford","BMW","Hyundai","Kia"])
        model_name = st.selectbox("Model", ["A","B","C","D","E"])
        fuel_type = st.selectbox("Fuel", ["Petrol","Diesel","CNG","Electric"])
        transmission = st.selectbox("Transmission", ["Manual","Automatic"])
        if st.button("Predict"):
            input_df = pd.DataFrame([{
                "year": year, "mileage": mileage, "engine_cc": engine_cc, "owners": owners,
                "brand": brand, "model": model_name, "fuel_type": fuel_type, "transmission": transmission,
            }])
            price = model.predict(input_df)[0]
            st.metric("Predicted Price", f"₹ {price:,.2f}")

elif page == "Customer Support":
    st.header("Customer Support Chat")
    if "chat" not in st.session_state:
        st.session_state.chat = st.session_state.support
    for msg in st.session_state.chat:
        st.write(f"{msg['role'].capitalize()}: {msg['text']}")
    message = st.text_input("Your Message")
    if st.button("Send"):
        st.session_state.chat.append({"role": "user", "text": message})
        st.session_state.chat.append({"role": "support", "text": "Thanks for reaching out! We'll get back soon."})
        save_support_log(st.session_state.chat)
        st.experimental_rerun()

elif page == "About":
    st.write("Demo project using Streamlit + Scikit-learn. No database used.")
