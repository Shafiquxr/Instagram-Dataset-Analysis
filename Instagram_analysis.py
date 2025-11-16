# ----------------------------------------------------------
# INSTAGRAM DATA ANALYSIS + ENGAGEMENT PREDICTION MODEL
# Clean + Corrected Version for VS Code
# ----------------------------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
import joblib


# ----------------------------------------------------------
# LOAD DATA
# ----------------------------------------------------------

FILE = "comments.csv"

if not os.path.exists(FILE):
    raise FileNotFoundError(f"Dataset '{FILE}' not found!")

df = pd.read_csv(FILE)

print("\n===== DATA PREVIEW =====\n")
print(df.head())
print("Shape:", df.shape)
print("\nMissing Values:\n", df.isnull().sum())


# ----------------------------------------------------------
# BASIC CLEANING
# ----------------------------------------------------------

df = df.drop_duplicates()

for col in df.columns:
    if df[col].dtype == "object":
        df[col] = df[col].fillna(df[col].mode()[0])
    else:
        df[col] = df[col].fillna(df[col].median())

print("\nAfter Cleaning:\n", df.isnull().sum())


# ----------------------------------------------------------
# FEATURE ENGINEERING (custom for your dataset)
# ----------------------------------------------------------

# Since dataset has no likes/followers, create engagement proxy:
df["engagement_rate"] = df["Hashtags used count"] * 1.0

print("\nNew Features Added: ['engagement_rate']")


# ----------------------------------------------------------
# SAVE PLOTS
# ----------------------------------------------------------

os.makedirs("plots", exist_ok=True)

plt.figure(figsize=(7, 5))
sns.histplot(df["engagement_rate"], kde=True)
plt.title("Engagement Rate Distribution")
plt.savefig("plots/engagement_rate_distribution.png")
plt.close()

plt.figure(figsize=(10, 6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("plots/correlation_heatmap.png")
plt.close()

print("\nPlots saved inside /plots folder")


# ----------------------------------------------------------
# MODELING
# ----------------------------------------------------------

df["high_engagement"] = (df["engagement_rate"] > df["engagement_rate"].median()).astype(int)

# ---- SAFE LABEL ENCODING ----
# Encode only TRUE categorical columns (object dtype)
categorical_cols = [col for col in df.columns if df[col].dtype == "object"]

label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

# Prepare features
X = df.drop("high_engagement", axis=1)
y = df["high_engagement"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=150, random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

print("\n===== MODEL PERFORMANCE =====\n")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\n", classification_report(y_test, y_pred))


# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.savefig("plots/confusion_matrix.png")
plt.close()

print("\nConfusion Matrix saved.")


# ----------------------------------------------------------
# SAVE MODEL + ENCODERS
# ----------------------------------------------------------

joblib.dump(model, "instagram_model.pkl")
joblib.dump(label_encoders, "label_encoders.pkl")

print("\nModel + Encoders saved.")


# ----------------------------------------------------------
# FINAL PREDICTION FUNCTION
# ----------------------------------------------------------

def predict_engagement(sample_dict):
    """Predict HIGH or LOW engagement for a single data sample."""

    input_df = pd.DataFrame([sample_dict])

    # Add missing columns
    for col in X.columns:
        if col not in input_df.columns:
            # Fill based on type
            if col in categorical_cols:
                input_df[col] = df[col].mode()[0]
            else:
                input_df[col] = df[col].median()

    # Encode safely
    for col in categorical_cols:
        le = label_encoders[col]

        # Replace unseen labels
        input_df[col] = input_df[col].astype(str).apply(
            lambda x: x if x in le.classes_ else le.classes_[0]
        )

        input_df[col] = le.transform(input_df[col].astype(str))

    # Align cols
    input_df = input_df[X.columns]

    pred = model.predict(input_df)[0]
    return "HIGH ENGAGEMENT" if pred == 1 else "LOW ENGAGEMENT"


# Test using first row
sample = X.iloc[0].to_dict()
print("\nSample Prediction:", predict_engagement(sample))
