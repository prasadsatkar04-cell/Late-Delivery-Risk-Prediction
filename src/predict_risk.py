
import os
import joblib
import pandas as pd
import numpy as np

# ---------- PROJECT PATHS ----------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "engineered_supply_chain.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "best_model.joblib"
)

PREPROCESSOR_PATH = os.path.join(
    BASE_DIR, "models", "preprocessor.joblib"
)

OUTPUT_PATH = os.path.join(
    BASE_DIR, "results", "delivery_risk_predictions.csv"
)

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

print("\n========== DELIVERY RISK PREDICTION ==========\n")

# ---------- LOAD DATA ----------
df = pd.read_csv(DATA_PATH, low_memory=False)

print("Dataset Loaded:", df.shape)

# ---------- LOAD MODEL ----------
model = joblib.load(MODEL_PATH)

preprocessor = joblib.load(PREPROCESSOR_PATH)

print("Best Model Loaded Successfully!")

# ---------- PREPARE FEATURES ----------
TARGET = "Late_delivery_risk"

drop_columns = [
    TARGET,
    "Days for shipping (real)",
    "Delivery Status",
    "Order Status",
    "shipping date (DateOrders)",
    "order date (DateOrders)",
    "Customer Fname",
    "Customer Lname",
    "Customer Street",
    "Customer Id",
    "Order Customer Id",
    "Order Id",
    "Order Item Id",
    "Product Card Id",
    "Category Id",
    "Department Id",
    "Customer Zipcode",
    "Order Profit Per Order",
    "Benefit per order",
    "Order Item Profit Ratio",
    "Profit Margin"
]

X = df.drop(
    columns=[col for col in drop_columns if col in df.columns]
)

# ---------- APPLY PREPROCESSING ----------
X_processed = preprocessor.transform(X)

# ---------- PREDICT PROBABILITY ----------
probabilities = model.predict_proba(X_processed)[:, 1]

# ---------- RISK CLASSIFICATION ----------
df["Late Delivery Probability"] = probabilities

df["Late Delivery Probability (%)"] = (
    probabilities * 100
).round(2)

df["Risk Category"] = np.select(
    [
        probabilities < 0.40,
        probabilities < 0.70
    ],
    [
        "Low Risk",
        "Medium Risk"
    ],
    default="High Risk"
)

df["Risk Priority"] = df["Risk Category"].map({
    "Low Risk": "Normal",
    "Medium Risk": "Monitor",
    "High Risk": "Immediate Attention"
})

df["Predicted Delivery Status"] = np.where(
    probabilities >= 0.50,
    "Late Risk",
    "On-Time Risk"
)

# ---------- SUMMARY ----------
print("\n========== RISK DISTRIBUTION ==========")

print(df["Risk Category"].value_counts())

print("\nRisk Percentage:")

print(
    df["Risk Category"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\nHigh Risk Orders:")

print(
    (df["Risk Category"] == "High Risk").sum()
)

# ---------- SAVE RESULTS ----------
df.to_csv(OUTPUT_PATH, index=False)

print("\nPredictions Saved Successfully!")

print("Output:", OUTPUT_PATH)

# ---------- DISPLAY SAMPLE ----------
print("\n========== SAMPLE PREDICTIONS ==========")

display_columns = [
    col for col in [
        "Order Id",
        "Shipping Mode",
        "Market",
        "Late Delivery Probability (%)",
        "Risk Category",
        "Risk Priority",
        "Predicted Delivery Status"
    ]
    if col in df.columns
]

print(df[display_columns].head(10).to_string(index=False))

print("\n========== PREDICTION COMPLETED ==========")
