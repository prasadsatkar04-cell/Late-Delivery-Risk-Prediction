
import pandas as pd
import numpy as np
import os

# ---------- PROJECT PATHS ----------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "cleaned_supply_chain.csv"
)

OUTPUT_PATH = os.path.join(
    BASE_DIR, "data", "engineered_supply_chain.csv"
)

REPORT_PATH = os.path.join(
    BASE_DIR, "results", "feature_engineering_report.txt"
)

os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)

print("\n========== FEATURE ENGINEERING STARTED ==========\n")

# ---------- LOAD DATA ----------
df = pd.read_csv(DATA_PATH)

print("Original Dataset Shape:", df.shape)

# ---------- NUMERICAL CONVERSION ----------
numeric_columns = [
    "Days for shipment (scheduled)",
    "Order Item Quantity",
    "Sales",
    "Order Item Total",
    "Order Item Discount",
    "Order Item Product Price",
    "Order Profit Per Order",
    "Product Price"
]

for col in numeric_columns:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# ---------- 1. SHIPPING PRESSURE INDEX ----------
if all(col in df.columns for col in [
    "Order Item Quantity",
    "Days for shipment (scheduled)"
]):

    scheduled_days = df["Days for shipment (scheduled)"].replace(0, np.nan)

    df["Shipping Pressure Index"] = (
        df["Order Item Quantity"] / scheduled_days
    )

    print("Shipping Pressure Index Created")

# ---------- 2. ORDER VALUE PER ITEM ----------
if all(col in df.columns for col in [
    "Order Item Total",
    "Order Item Quantity"
]):

    quantity = df["Order Item Quantity"].replace(0, np.nan)

    df["Order Value Per Item"] = (
        df["Order Item Total"] / quantity
    )

    print("Order Value Per Item Created")

# ---------- 3. DISCOUNT PRESSURE ----------
if all(col in df.columns for col in [
    "Order Item Discount",
    "Order Item Product Price"
]):

    price = df["Order Item Product Price"].replace(0, np.nan)

    df["Discount Pressure"] = (
        df["Order Item Discount"] / price
    )

    print("Discount Pressure Created")

# ---------- 4. PROFIT MARGIN ----------
if all(col in df.columns for col in [
    "Order Profit Per Order",
    "Sales"
]):

    sales = df["Sales"].replace(0, np.nan)

    df["Profit Margin"] = (
        df["Order Profit Per Order"] / sales
    )

    print("Profit Margin Created")

# ---------- 5. SHIPPING MODE FLAGS ----------
if "Shipping Mode" in df.columns:

    shipping_mode = df["Shipping Mode"].astype(str).str.strip().str.lower()

    df["Is Express Shipping"] = shipping_mode.isin(
        ["first class", "same day"]
    ).astype(int)

    df["Is Standard Shipping"] = (
        shipping_mode == "standard class"
    ).astype(int)

    print("Shipping Mode Features Created")

# ---------- 6. ORDER DATE FEATURES ----------
date_column = "order date (DateOrders)"

if date_column in df.columns:

    order_date = pd.to_datetime(
        df[date_column],
        errors="coerce"
    )

    df["Order Month"] = order_date.dt.month

    df["Order Day Of Week"] = order_date.dt.dayofweek

    df["Is Weekend Order"] = (
        order_date.dt.dayofweek >= 5
    ).astype(int)

    print("Order Date Features Created")

# ---------- REMOVE ACTUAL SHIPPING DATE ----------
# Actual shipping date is not available at the
# before-shipment prediction stage.

post_shipment_columns = [
    "shipping date (DateOrders)"
]

existing_columns = [
    col for col in post_shipment_columns
    if col in df.columns
]

df = df.drop(columns=existing_columns)

print("\nPost-shipment Columns Removed:", existing_columns)

# ---------- HANDLE INFINITE VALUES ----------
df = df.replace([np.inf, -np.inf], np.nan)

# ---------- FEATURE SUMMARY ----------
new_features = [
    "Shipping Pressure Index",
    "Order Value Per Item",
    "Discount Pressure",
    "Profit Margin",
    "Is Express Shipping",
    "Is Standard Shipping",
    "Order Month",
    "Order Day Of Week",
    "Is Weekend Order"
]

created_features = [
    col for col in new_features if col in df.columns
]

print("\n========== NEW FEATURES ==========")

for feature in created_features:
    print(feature)

# ---------- FINAL DATASET ----------
print("\nOriginal + New Dataset Shape:", df.shape)

# ---------- SAVE DATASET ----------
df.to_csv(OUTPUT_PATH, index=False)

print("\nEngineered Dataset Saved Successfully!")
print("Location:", OUTPUT_PATH)

# ---------- SAVE REPORT ----------
with open(REPORT_PATH, "w", encoding="utf-8") as file:

    file.write("FEATURE ENGINEERING REPORT\n")
    file.write("============================\n")

    file.write(f"Total Rows: {df.shape[0]}\n")
    file.write(f"Total Columns: {df.shape[1]}\n")

    file.write("\nCreated Features:\n")

    for feature in created_features:
        file.write(feature + "\n")

    file.write("\nFinal Dataset Columns:\n")

    for column in df.columns:
        file.write(column + "\n")

print("\nFeature Engineering Report Saved!")

print("\n========== FEATURE ENGINEERING COMPLETED ==========")
