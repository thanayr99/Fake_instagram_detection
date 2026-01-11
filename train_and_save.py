

import os
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)

DATA_PATH = "train.csv"
OUT_RF = "rf_model.pkl"
OUT_LOG = "log_model.pkl"
OUT_SCALER = "scaler.pkl"
OUT_FEATURES = "features.pkl"

def load_data(path=DATA_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Place train.csv in the same folder.")
    df = pd.read_csv(path)
    return df

def preprocess(df):
    # assume target column named 'fake'
    if "fake" not in df.columns:
        raise KeyError("Expected target column named 'fake' in the CSV.")
    X = df.drop(columns=["fake"]).copy()
    y = df["fake"].copy()

    # engineered features (same as before)
    for col in ["#followers", "#follows", "#posts"]:
        if col in X.columns:
            X[f"log_{col}"] = np.log1p(X[col])

    if "#followers" in X.columns and "#follows" in X.columns:
        X["ff_ratio"] = X["#followers"] / (X["#follows"] + 1)

    if "#posts" in X.columns and "#followers" in X.columns:
        X["posts_per_follower"] = X["#posts"] / (X["#followers"] + 1)

    # Replace infinite and NaN
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

    # keep numeric features only (consistent with earlier work)
    X_num = X.select_dtypes(include=[np.number]).copy()
    return X_num, y

def train_and_save():
    print("Loading data...")
    df = load_data(DATA_PATH)
    print("Preprocessing...")
    X, y = preprocess(df)
    print(f"Features after preprocessing: {len(X.columns)} columns")

    # split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Train / test size: {X_train.shape[0]} / {X_test.shape[0]}")

    # --- Logistic Regression (with scaling) ---
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    log_model = LogisticRegression(max_iter=1000, random_state=42)
    log_model.fit(X_train_scaled, y_train)

    y_pred_log = log_model.predict(X_test_scaled)
    y_proba_log = log_model.predict_proba(X_test_scaled)[:, 1]

    print("\n--- Logistic Regression Evaluation ---")
    print("Accuracy:", accuracy_score(y_test, y_pred_log))
    print("Precision:", precision_score(y_test, y_pred_log, zero_division=0))
    print("Recall:", recall_score(y_test, y_pred_log, zero_division=0))
    print("F1 Score:", f1_score(y_test, y_pred_log, zero_division=0))
    print("ROC AUC:", roc_auc_score(y_test, y_proba_log))

    # --- Random Forest (no scaling required) ---
    rf_model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)

    y_pred_rf = rf_model.predict(X_test)
    y_proba_rf = rf_model.predict_proba(X_test)[:, 1]

    print("\n--- Random Forest Evaluation ---")
    print("Accuracy:", accuracy_score(y_test, y_pred_rf))
    print("Precision:", precision_score(y_test, y_pred_rf, zero_division=0))
    print("Recall:", recall_score(y_test, y_pred_rf, zero_division=0))
    print("F1 Score:", f1_score(y_test, y_pred_rf, zero_division=0))
    print("ROC AUC:", roc_auc_score(y_test, y_proba_rf))

    # Confusion matrix (Logistic)
    cm = confusion_matrix(y_test, y_pred_log)
    plt.figure(figsize=(4.5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title("Confusion Matrix - Logistic Regression")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    try:
        plt.show()
    except Exception:
        # Running in headless environment: save image
        plt.savefig("confusion_matrix_logistic.png")
        print("Saved confusion_matrix_logistic.png")

    # Feature importances (RandomForest)
    importances = rf_model.feature_importances_
    features = X.columns
    feat_imp = pd.DataFrame({"Feature": features, "Importance": importances})
    feat_imp = feat_imp.sort_values(by="Importance", ascending=False).reset_index(drop=True)
    print("\n--- Top 10 Important Features (RandomForest) ---")
    print(feat_imp.head(10).to_string(index=False))

    # Classification report (Logistic)
    print("\n--- Classification Report (Logistic Regression) ---")
    print(classification_report(y_test, y_pred_log, zero_division=0))

    # Save models and artifacts
    print("\nSaving artifacts...")
    joblib.dump(rf_model, OUT_RF)
    joblib.dump(log_model, OUT_LOG)
    joblib.dump(scaler, OUT_SCALER)
    joblib.dump(list(features), OUT_FEATURES)
    print(f"Saved: {OUT_RF}, {OUT_LOG}, {OUT_SCALER}, {OUT_FEATURES}")

    # Example prediction (Logistic)
    example = pd.DataFrame([{
        "profile pic": 1,
        "nums/length username": 0.2,
        "fullname words": 1,
        "nums/length fullname": 0.0,
        "name==username": 0,
        "description length": 25,
        "external URL": 0,
        "private": 0,
        "#posts": 40,
        "#followers": 500,
        "#follows": 300
    }])

    # apply same feature engineering as preprocess
    for col in ["#followers", "#follows", "#posts"]:
        if col in example.columns:
            example[f"log_{col}"] = np.log1p(example[col])
    example["ff_ratio"] = example["#followers"] / (example["#follows"] + 1)
    example["posts_per_follower"] = example["#posts"] / (example["#followers"] + 1)
    example = example.replace([np.inf, -np.inf], np.nan).fillna(0)

    # align columns and scale for logistic prediction
    # If any features are missing in example, fill with 0
    for c in features:
        if c not in example.columns:
            example[c] = 0
    example = example[features]

    # logistic uses scaler
    example_scaled = scaler.transform(example)
    example_pred = log_model.predict(example_scaled)[0]
    example_prob = log_model.predict_proba(example_scaled)[0][1]

    print("\n--- Example Prediction (Logistic) ---")
    print("Predicted Class (1=Fake, 0=Real):", int(example_pred))
    print("Fake probability:", float(example_prob))

if __name__ == "__main__":
    train_and_save()
