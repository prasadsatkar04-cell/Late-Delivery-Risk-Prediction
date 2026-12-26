
import pandas as pd
import os

# ---------- PROJECT PATHS ----------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "DataCoSupplyChainDataset.csv"
)

OUTPUT_PATH = os.path.join(
    BASE_DIR, "data", "cleaned_supply_chain.csv"
)

REPORT_PATH = os.path.join(
    BASE_DIR, "results", "cleaning_report.txt"
)

os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)

print("\n========== DATA CLEANING STARTED ==========\n")

# ---------- LOAD DATA ----------
df = pd.read_csv(DATA_PATH, encoding="latin1", low_memory=False)

print("Original Dataset Shape:", df.shape)

original_rows = len(df)

# ---------- REMOVE DUPLICATES ----------
duplicates = df.duplicated().sum()

df = df.drop_duplicates().copy()

print("\nDuplicates Removed:", duplicates)

# ---------- HANDLE INVALID VALUES ----------
df = df.replace(r"^\s*$", pd.NA, regex=True)
df = df.replace(["?", "NULL", "null", "None"], pd.NA)

# ---------- REMOVE ROWS WITH MISSING TARGET ----------
target = "Late_delivery_risk"

if target not in df.columns:
    raise ValueError("Late_delivery_risk column not found!")

df[target] = pd.to_numeric(df[target], errors="coerce")

missing_target = df[target].isna().sum()

df = df.dropna(subset=[target]).copy()

# Keep only valid binary target values
df = df[df[target].isin([0, 1])].copy()

df[target] = df[target].astype(int)

print("Rows Removed Due to Invalid Target:", missing_target)

# ---------- REMOVE DATA LEAKAGE COLUMNS ----------
leakage_columns = [
    "Days for shipping (real)",
    "Delivery Status",
    "Order Status"
]

existing_leakage = [
    col for col in leakage_columns if col in df.columns
]

df = df.drop(columns=existing_leakage)

print("\nData Leakage Columns Removed:")
print(existing_leakage)

# ---------- REMOVE UNNECESSARY IDENTIFIERS ----------
unnecessary_columns = [
    "Customer Fname",
    "Customer Lname",
    "Customer Street",
    "Customer Id",
    "Order Customer Id",
    "Product Card Id",
    "Order Id",
    "Order Item Id",
    "Category Id",
    "Department Id",
    "Customer Zipcode"
]

existing_unnecessary = [
    col for col in unnecessary_columns if col in df.columns
]

df = df.drop(columns=existing_unnecessary)

print("\nUnnecessary Columns Removed:")
print(existing_unnecessary)

# ---------- CLEAN CATEGORICAL VALUES ----------
for col in df.select_dtypes(include=["object"]).columns:

    df[col] = df[col].astype("string").str.strip()

    df[col] = df[col].replace("", pd.NA)

# ---------- CHECK MISSING VALUES ----------
missing_values = df.isnull().sum()

missing_values = missing_values[missing_values > 0]

print("\n========== MISSING VALUES ==========")

if missing_values.empty:
    print("No missing values found!")
else:
    print(missing_values)

# ---------- TARGET DISTRIBUTION ----------
print("\n========== TARGET DISTRIBUTION ==========")

print(df[target].value_counts())

print("\nTarget Percentage:")

print(
    df[target]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

# ---------- FINAL DATASET INFORMATION ----------
print("\n========== CLEANED DATASET ==========")

print("Final Rows:", df.shape[0])
print("Final Columns:", df.shape[1])

print("\nRemaining Duplicate Rows:", df.duplicated().sum())

# ---------- SAVE CLEANED DATA ----------
df.to_csv(OUTPUT_PATH, index=False)

print("\nCleaned dataset saved successfully!")
print("File Location:", OUTPUT_PATH)

# ---------- SAVE CLEANING REPORT ----------
with open(REPORT_PATH, "w", encoding="utf-8") as file:

    file.write("LATE DELIVERY DATA CLEANING REPORT\n")
    file.write("====================================\n")

    file.write(f"Original Rows: {original_rows}\n")
    file.write(f"Duplicates Removed: {duplicates}\n")
    file.write(f"Invalid Target Rows: {missing_target}\n")

    file.write(f"\nFinal Rows: {df.shape[0]}\n")
    file.write(f"Final Columns: {df.shape[1]}\n")

    file.write("\nRemoved Leakage Columns:\n")
    file.write(str(existing_leakage))

    file.write("\n\nRemoved Unnecessary Columns:\n")
    file.write(str(existing_unnecessary))

    file.write("\n\nMissing Values:\n")
    file.write(missing_values.to_string())

print("\nCleaning report saved successfully!")

print("\n========== DATA CLEANING COMPLETED ==========")
