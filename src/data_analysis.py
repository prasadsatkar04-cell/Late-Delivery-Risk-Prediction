
import pandas as pd
import os

# ---------- PROJECT PATH ----------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "DataCoSupplyChainDataset.csv"
)

# ---------- LOAD DATASET ----------
print("\n========== DATASET LOADING ==========\n")

df = pd.read_csv(DATA_PATH, encoding="latin1", low_memory=False)

print("Dataset loaded successfully!")

# ---------- DATASET SHAPE ----------
print("\n========== DATASET SHAPE ==========")

print("Total Rows:", df.shape[0])
print("Total Columns:", df.shape[1])

# ---------- FIRST FIVE RECORDS ----------
print("\n========== FIRST FIVE RECORDS ==========")

print(df.head())

# ---------- COLUMN INFORMATION ----------
print("\n========== COLUMN INFORMATION ==========")

print(df.info())

# ---------- MISSING VALUES ----------
print("\n========== MISSING VALUES ==========")

missing = df.isnull().sum()

missing = missing[missing > 0].sort_values(ascending=False)

if missing.empty:
    print("No missing values found!")
else:
    print(missing)

# ---------- DUPLICATE RECORDS ----------
print("\n========== DUPLICATE RECORDS ==========")

print("Total Duplicate Rows:", df.duplicated().sum())

# ---------- TARGET VARIABLE ----------
print("\n========== LATE DELIVERY RISK ==========")

if "Late_delivery_risk" in df.columns:

    print(df["Late_delivery_risk"].value_counts())

    print("\nTarget Percentage:")

    print(
        df["Late_delivery_risk"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

else:
    print("Target column not found!")

# ---------- NUMERICAL SUMMARY ----------
print("\n========== NUMERICAL SUMMARY ==========")

print(df.describe())

# ---------- CATEGORICAL SUMMARY ----------
print("\n========== CATEGORICAL SUMMARY ==========")

print(df.describe(include="object"))

# ---------- SAVE DATASET INFORMATION ----------
output_path = os.path.join(
    BASE_DIR, "results", "dataset_summary.txt"
)

os.makedirs(os.path.dirname(output_path), exist_ok=True)

with open(output_path, "w", encoding="utf-8") as file:

    file.write("DATASET SUMMARY\n")
    file.write("====================\n")
    file.write(f"Rows: {df.shape[0]}\n")
    file.write(f"Columns: {df.shape[1]}\n")
    file.write(f"Duplicate Rows: {df.duplicated().sum()}\n")
    file.write("\nMISSING VALUES:\n")
    file.write(df.isnull().sum().to_string())
    file.write("\n\nDATASET INFORMATION:\n")
    df.info(buf=file)

print("\nDataset summary saved successfully!")

print("\n========== ANALYSIS COMPLETED ==========")
