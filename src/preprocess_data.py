
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

# ---------- PROJECT PATHS ----------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "engineered_supply_chain.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULT_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

print("\n========== ML PREPROCESSING STARTED ==========\n")

# ---------- LOAD DATA ----------
df = pd.read_csv(DATA_PATH, low_memory=False)

print("Dataset Loaded Successfully!")
print("Original Shape:", df.shape)

# ---------- TARGET VARIABLE ----------
TARGET = "Late_delivery_risk"

if TARGET not in df.columns:
    raise ValueError("Target column not found!")

df = df.dropna(subset=[TARGET]).copy()

y = pd.to_numeric(df[TARGET], errors="coerce")
valid_rows = y.isin([0, 1])

df = df.loc[valid_rows].copy()
y = y.loc[valid_rows].astype(int)

# ---------- REMOVE LEAKAGE AND UNSUITABLE COLUMNS ----------
drop_columns = [
    "Late_delivery_risk",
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

# ---------- REMOVE EMPTY COLUMNS ----------
empty_columns = X.columns[X.isna().all()].tolist()

if empty_columns:
    X = X.drop(columns=empty_columns)

print("\nEmpty Columns Removed:", empty_columns)

# ---------- CLEAN DATA TYPES ----------
# Convert numeric-looking columns to numeric.
for col in X.columns:

    if X[col].dtype == "object":

        converted = pd.to_numeric(X[col], errors="coerce")

        if converted.notna().mean() > 0.95:
            X[col] = converted

# ---------- IDENTIFY FEATURE TYPES ----------
numeric_features = X.select_dtypes(
    include=["number", "bool"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category", "string"]
).columns.tolist()

print("\nNumerical Features:", len(numeric_features))
print("Categorical Features:", len(categorical_features))

# ---------- NUMERICAL PIPELINE ----------
numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler(with_mean=False))
    ]
)

# ---------- CATEGORICAL PIPELINE ----------
categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

# ---------- COLUMN TRANSFORMER ----------
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features)
    ],
    remainder="drop"
)

# ---------- TRAIN TEST SPLIT ----------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n========== DATA SPLITTING ==========")

print("Training Records:", X_train.shape[0])
print("Testing Records:", X_test.shape[0])

print("\nTraining Target Distribution:")
print(y_train.value_counts(normalize=True).round(3))

# ---------- FIT PREPROCESSOR ----------
print("\nProcessing Training Data...")

X_train_processed = preprocessor.fit_transform(X_train)

print("Processing Testing Data...")

X_test_processed = preprocessor.transform(X_test)

# ---------- FEATURE NAMES ----------
feature_names = preprocessor.get_feature_names_out()

print("\nProcessed Training Shape:", X_train_processed.shape)
print("Processed Testing Shape:", X_test_processed.shape)

# ---------- SAVE ARTIFACTS ----------
joblib.dump(
    preprocessor,
    os.path.join(MODEL_DIR, "preprocessor.joblib")
)

joblib.dump(
    {
        "X_train": X_train_processed,
        "X_test": X_test_processed,
        "y_train": y_train.to_numpy(),
        "y_test": y_test.to_numpy(),
        "feature_names": feature_names
    },
    os.path.join(MODEL_DIR, "preprocessed_data.joblib"),
    compress=3
)

# ---------- SAVE PREPROCESSING REPORT ----------
with open(
    os.path.join(RESULT_DIR, "preprocessing_report.txt"),
    "w",
    encoding="utf-8"
) as file:

    file.write("ML PREPROCESSING REPORT\n")
    file.write("========================\n")

    file.write(f"Total Records: {len(X)}\n")
    file.write(f"Training Records: {len(X_train)}\n")
    file.write(f"Testing Records: {len(X_test)}\n")

    file.write(f"\nNumerical Features: {len(numeric_features)}\n")
    file.write(f"Categorical Features: {len(categorical_features)}\n")

    file.write(f"\nProcessed Features: {len(feature_names)}\n")

    file.write("\nRemoved Columns:\n")
    file.write(str(drop_columns))

print("\nPreprocessor Saved Successfully!")
print("Processed Data Saved Successfully!")
print("Preprocessing Report Saved Successfully!")

print("\n========== PREPROCESSING COMPLETED ==========")

