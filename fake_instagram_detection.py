# ================================================================
# Fake Instagram Account Detection System
# Author: Thanay Reddy
# ================================================================

# Import Libraries
import pandas as pd
import numpy as np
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

# ================================================================
# STEP 1: Load Dataset
# ================================================================

# NOTE: Change this path if needed
data_path = "train.csv"

df = pd.read_csv(data_path)
print("✅ Dataset loaded successfully!")
print(f"Shape: {df.shape}")
print(df.head())

# ================================================================
# STEP 2: Basic Info
# ================================================================

print("\n--- Dataset Information ---")
print(df.info())
print(df.describe())

# ================================================================
# STEP 3: Define Features and Target
# ================================================================

X = df.drop(columns=["fake"])
y = df["fake"]

# ================================================================
# STEP 4: Feature Engineering
# ================================================================

# Add log-transformed features for large numeric values
for col in ["#followers", "#follows", "#posts"]:
    if col in X.columns:
        X[f"log_{col}"] = np.log1p(X[col])

# Add follower/following ratio
if "#followers" in X.columns and "#follows" in X.columns:
    X["ff_ratio"] = X["#followers"] / (X["#follows"] + 1)

# Posts per follower ratio
if "#posts" in X.columns and "#followers" in X.columns:
    X["posts_per_follower"] = X["#posts"] / (X["#followers"] + 1)

# Replace inf/nan with 0
X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

# ================================================================
# STEP 5: Train-Test Split
# ================================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("\nData Split Completed:")
print(f"Training Samples: {len(X_train)}")
print(f"Testing Samples: {len(X_test)}")

# ================================================================
# STEP 6: Train Logistic Regression Model
# ================================================================

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train_scaled, y_train)

y_pred_log = log_model.predict(X_test_scaled)
y_proba_log = log_model.predict_proba(X_test_scaled)[:, 1]

print("\n--- Logistic Regression Evaluation ---")
print("Accuracy:", accuracy_score(y_test, y_pred_log))
print("Precision:", precision_score(y_test, y_pred_log))
print("Recall:", recall_score(y_test, y_pred_log))
print("F1 Score:", f1_score(y_test, y_pred_log))
print("ROC AUC:", roc_auc_score(y_test, y_proba_log))

# ================================================================
# STEP 7: Train Random Forest Model
# ================================================================

rf_model = RandomForestClassifier(n_estimators=200, random_state=42)
rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)
y_proba_rf = rf_model.predict_proba(X_test)[:, 1]

print("\n--- Random Forest Evaluation ---")
print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print("Precision:", precision_score(y_test, y_pred_rf))
print("Recall:", recall_score(y_test, y_pred_rf))
print("F1 Score:", f1_score(y_test, y_pred_rf))
print("ROC AUC:", roc_auc_score(y_test, y_proba_rf))

# ================================================================
# STEP 8: Confusion Matrix
# ================================================================

cm = confusion_matrix(y_test, y_pred_log)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
plt.title("Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ================================================================
# STEP 9: Feature Importance (Random Forest)
# ================================================================

importances = rf_model.feature_importances_
features = X.columns
feat_imp = pd.DataFrame({"Feature": features, "Importance": importances})
feat_imp = feat_imp.sort_values(by="Importance", ascending=False)

print("\n--- Top 10 Important Features ---")
print(feat_imp.head(10))

plt.figure(figsize=(10, 6))
sns.barplot(x="Importance", y="Feature", data=feat_imp.head(10), palette="viridis")
plt.title("Top 10 Feature Importances - Random Forest")
plt.tight_layout()
plt.show()

# ================================================================
# STEP 10: Final Classification Report
# ================================================================

print("\n--- Classification Report (Logistic Regression) ---")
print(classification_report(y_test, y_pred_log))

# ================================================================
# STEP 11: Predict on New Data Example
# ================================================================

# Example new account (you can modify these values)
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

# Apply same feature engineering
for col in ["#followers", "#follows", "#posts"]:
    example[f"log_{col}"] = np.log1p(example[col])
example["ff_ratio"] = example["#followers"] / (example["#follows"] + 1)
example["posts_per_follower"] = example["#posts"] / (example["#followers"] + 1)
example = example.replace([np.inf, -np.inf], np.nan).fillna(0)

# Scale and predict
example_scaled = scaler.transform(example)
prediction = log_model.predict(example_scaled)
probability = log_model.predict_proba(example_scaled)[0][1]

print("\n--- Example Prediction ---")
print("Predicted Class (1=Fake, 0=Real):", prediction[0])
print(f"Fake Probability: {probability:.2f}")

# ================================================================
# END
# ================================================================
