
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ---------- PROJECT PATHS ----------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data", "cleaned_supply_chain.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "results", "eda")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------- DESIGN ----------
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)

print("\n========== EDA ANALYSIS STARTED ==========\n")

# ---------- LOAD DATA ----------
df = pd.read_csv(DATA_PATH)

print("Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)

# ---------- TARGET LABEL ----------
df["Delivery Risk"] = df["Late_delivery_risk"].map({
    0: "On Time",
    1: "Late"
})

# ---------- 1. DELIVERY DISTRIBUTION ----------
plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Delivery Risk",
    hue="Delivery Risk",
    palette="Set2",
    legend=False
)

plt.title("Late vs On-Time Delivery Distribution")
plt.xlabel("Delivery Status")
plt.ylabel("Number of Orders")

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "01_delivery_distribution.png"))
plt.close()

print("Chart 1 Completed")

# ---------- 2. SHIPPING MODE ----------
if "Shipping Mode" in df.columns:

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=df,
        x="Shipping Mode",
        y="Late_delivery_risk",
        hue="Shipping Mode",
        estimator="mean",
        errorbar=None,
        palette="viridis",
        legend=False
    )

    plt.title("Late Delivery Risk by Shipping Mode")
    plt.xlabel("Shipping Mode")
    plt.ylabel("Late Delivery Rate")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "02_shipping_mode.png"))
    plt.close()

    print("Chart 2 Completed")

# ---------- 3. MARKET ----------
if "Market" in df.columns:

    market_risk = (
        df.groupby("Market")["Late_delivery_risk"]
        .mean()
        .sort_values(ascending=False)
        .reset_index()
    )

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=market_risk,
        x="Late_delivery_risk",
        y="Market",
        hue="Market",
        palette="magma",
        legend=False
    )

    plt.title("Late Delivery Risk by Market")
    plt.xlabel("Late Delivery Rate")
    plt.ylabel("Market")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "03_market_risk.png"))
    plt.close()

    print("Chart 3 Completed")

# ---------- 4. CUSTOMER SEGMENT ----------
if "Customer Segment" in df.columns:

    plt.figure(figsize=(9, 5))

    sns.barplot(
        data=df,
        x="Customer Segment",
        y="Late_delivery_risk",
        hue="Customer Segment",
        estimator="mean",
        errorbar=None,
        palette="coolwarm",
        legend=False
    )

    plt.title("Late Delivery Risk by Customer Segment")
    plt.xlabel("Customer Segment")
    plt.ylabel("Late Delivery Rate")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "04_customer_segment.png"))
    plt.close()

    print("Chart 4 Completed")

# ---------- 5. PRODUCT CATEGORY ----------
if "Category Name" in df.columns:

    category_risk = (
        df.groupby("Category Name")["Late_delivery_risk"]
        .mean()
        .sort_values(ascending=False)
        .head(15)
        .reset_index()
    )

    plt.figure(figsize=(12, 7))

    sns.barplot(
        data=category_risk,
        x="Late_delivery_risk",
        y="Category Name",
        hue="Category Name",
        palette="rocket",
        legend=False
    )

    plt.title("Top 15 Categories by Late Delivery Risk")
    plt.xlabel("Late Delivery Rate")
    plt.ylabel("Product Category")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "05_category_risk.png"))
    plt.close()

    print("Chart 5 Completed")

# ---------- 6. ORDER REGION ----------
if "Order Region" in df.columns:

    region_risk = (
        df.groupby("Order Region")["Late_delivery_risk"]
        .mean()
        .sort_values(ascending=False)
        .reset_index()
    )

    plt.figure(figsize=(12, 7))

    sns.barplot(
        data=region_risk,
        x="Late_delivery_risk",
        y="Order Region",
        hue="Order Region",
        palette="crest",
        legend=False
    )

    plt.title("Late Delivery Risk by Order Region")
    plt.xlabel("Late Delivery Rate")
    plt.ylabel("Order Region")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "06_region_risk.png"))
    plt.close()

    print("Chart 6 Completed")

# ---------- 7. SCHEDULED SHIPPING DAYS ----------
if "Days for shipment (scheduled)" in df.columns:

    plt.figure(figsize=(10, 6))

    sns.countplot(
        data=df,
        x="Days for shipment (scheduled)",
        hue="Delivery Risk",
        palette="Set2"
    )

    plt.title("Scheduled Shipping Days vs Delivery Risk")
    plt.xlabel("Scheduled Shipping Days")
    plt.ylabel("Number of Orders")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "07_scheduled_days.png"))
    plt.close()

    print("Chart 7 Completed")

# ---------- FINAL SUMMARY ----------
print("\n========== EDA SUMMARY ==========")

print("\nDelivery Distribution:")
print(df["Delivery Risk"].value_counts())

print("\nLate Delivery Percentage:")
print(round(df["Late_delivery_risk"].mean() * 100, 2), "%")

print("\nEDA charts saved at:")
print(OUTPUT_DIR)

print("\n========== EDA COMPLETED ==========")
