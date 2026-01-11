# streamlit_app.py
# Simple Streamlit frontend for the saved RandomForest model
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

st.set_page_config(page_title="Fake Instagram Detector", layout="centered")
st.title("Fake Instagram Account Detector")

MODEL_PATH = "rf_model.pkl"
FEATURES_PATH = "features.pkl"
SCALER_PATH = "scaler.pkl"   # optional, not required for RF but included if you want to use logistic

if not os.path.exists(MODEL_PATH) or not os.path.exists(FEATURES_PATH):
    st.error("Model or features file not found. Run `train_and_save.py` first to create rf_model.pkl and features.pkl.")
    st.stop()

model = joblib.load(MODEL_PATH)
features = joblib.load(FEATURES_PATH)
scaler = joblib.load(SCALER_PATH) if os.path.exists(SCALER_PATH) else None

st.sidebar.header("Profile inputs (fill values)")
profile_pic = 1 if st.sidebar.checkbox("Has profile pic", value=True) else 0
nums_len_username = st.sidebar.number_input("nums/length username (0-1)", min_value=0.0, max_value=1.0, value=0.0, step=0.01)
fullname_words = st.sidebar.number_input("fullname words (integer)", min_value=0, value=1, step=1)
nums_len_fullname = st.sidebar.number_input("nums/length fullname (0-1)", min_value=0.0, max_value=1.0, value=0.0, step=0.01)
name_eq_username = 1 if st.sidebar.checkbox("name == username", value=False) else 0
description_length = st.sidebar.number_input("description length (chars)", min_value=0, value=20, step=1)
external_url = 1 if st.sidebar.checkbox("Has external URL", value=False) else 0
private = 1 if st.sidebar.checkbox("Private account", value=False) else 0
posts = st.sidebar.number_input("#posts", min_value=0, value=10, step=1)
followers = st.sidebar.number_input("#followers", min_value=0, value=100, step=1)
follows = st.sidebar.number_input("#follows", min_value=0, value=50, step=1)

if st.button("Predict"):
    row = {
        "profile pic": profile_pic,
        "nums/length username": nums_len_username,
        "fullname words": fullname_words,
        "nums/length fullname": nums_len_fullname,
        "name==username": name_eq_username,
        "description length": description_length,
        "external URL": external_url,
        "private": private,
        "#posts": posts,
        "#followers": followers,
        "#follows": follows
    }
    df = pd.DataFrame([row])

    # apply same engineering as training
    for col in ['#followers', '#follows', '#posts']:
        if col in df.columns:
            df[f"log_{col}"] = np.log1p(df[col])
    df['ff_ratio'] = df['#followers'] / (df['#follows'] + 1)
    df['posts_per_follower'] = df['#posts'] / (df['#followers'] + 1)

    df = df.replace([np.inf, -np.inf], np.nan).fillna(0)

    # ensure all training features exist in df
    for c in features:
        if c not in df.columns:
            df[c] = 0.0

    X = df[features]

    # if model needs scaling (we used RF, but keep this for completeness)
    if scaler is not None and hasattr(model, "coef_"):
        # only scale if model expects scaled input (logistic)
        X_scaled = scaler.transform(X)
        pred = model.predict(X_scaled)[0]
        prob = model.predict_proba(X_scaled)[0][1] if hasattr(model, "predict_proba") else None
    else:
        pred = model.predict(X)[0]
        prob = model.predict_proba(X)[0][1] if hasattr(model, "predict_proba") else None

    st.subheader("Prediction result")
    st.write("Predicted class:", "**Fake**" if int(pred) == 1 else "**Real**")
    if prob is not None:
        st.write(f"Fake probability: **{prob:.2f}**")

    st.write("Input and engineered features:")
    st.dataframe(X.T.style.format("{:.4f}"))
