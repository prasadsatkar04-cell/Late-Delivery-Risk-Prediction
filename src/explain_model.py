
import os
import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------- PROJECT PATHS ----------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULT_DIR = os.path.join(BASE_DIR, "results", "explainability")

os.makedirs(RESULT_DIR, exist_ok=True)

print("\n========== EXPLAINABLE AI STARTED ==========\n")

# ---------- LOAD MODEL AND DATA ----------
model = joblib.load(
    os.path.join(MODEL_DIR, "best_model.joblib")
)

data = joblib.load(
    os.path.join(MODEL_DIR, "preprocessed_data.joblib")
)

X_train = data["X_train"]
X_test = data["X_test"]

feature_names = data["feature_names"]

# ---------- CONVERT SPARSE DATA ----------
def to_dense(matrix):
    if hasattr(matrix, "toarray"):
        return matrix.toarray()
    return np.asarray(matrix)

# Use a small representative sample to control memory usage.
background = to_dense(X_train[:100])
explain_data = to_dense(X_test[:300])

print("Model Loaded Successfully!")
print("Background Shape:", background.shape)
print("Explanation Sample Shape:", explain_data.shape)

# ---------- CREATE SHAP EXPLAINER ----------
print("\nCreating SHAP Explainer...")

explainer = shap.Explainer(
    model,
    background,
    feature_names=list(feature_names)
)

# ---------- CALCULATE SHAP VALUES ----------
print("Calculating SHAP Values...")

shap_values = explainer(
    explain_data,
    check_additivity=False
)

# Handle binary classification output
if shap_values.values.ndim == 3:
    shap_values = shap_values[:, :, 1]

    if np.ndim(shap_values.base_values) == 2:
        shap_values.base_values = shap_values.base_values[:, 1]

print("\nSHAP Values Calculated Successfully!")

# ---------- 1. GLOBAL FEATURE IMPORTANCE ----------
print("\nGenerating Feature Importance Chart...")

plt.figure()

shap.plots.bar(
    shap_values,
    max_display=20,
    show=False
)

plt.title("Top 20 SHAP Feature Importance")

plt.tight_layout()

plt.savefig(
    os.path.join(RESULT_DIR, "shap_feature_importance.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ---------- 2. SHAP SUMMARY PLOT ----------
print("Generating SHAP Summary Plot...")

plt.figure()

shap.plots.beeswarm(
    shap_values,
    max_display=20,
    show=False
)

plt.title("SHAP Summary - Delivery Risk")

plt.tight_layout()

plt.savefig(
    os.path.join(RESULT_DIR, "shap_summary.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ---------- 3. INDIVIDUAL ORDER EXPLANATION ----------
print("Generating Individual Prediction Explanation...")

plt.figure()

shap.plots.waterfall(
    shap_values[0],
    max_display=15,
    show=False
)

plt.title("Individual Order Risk Explanation")

plt.tight_layout()

plt.savefig(
    os.path.join(RESULT_DIR, "individual_order_explanation.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ---------- SAVE FEATURE IMPORTANCE TABLE ----------
mean_importance = np.abs(shap_values.values).mean(axis=0)

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Mean Absolute SHAP Value": mean_importance
})

importance_df = importance_df.sort_values(
    by="Mean Absolute SHAP Value",
    ascending=False
)

importance_df.to_csv(
    os.path.join(RESULT_DIR, "shap_importance.csv"),
    index=False
)

# ---------- DISPLAY TOP FEATURES ----------
print("\n========== TOP 20 RISK DRIVERS ==========")

print(importance_df.head(20).to_string(index=False))

# ---------- SAVE REPORT ----------
with open(
    os.path.join(RESULT_DIR, "explainability_report.txt"),
    "w",
    encoding="utf-8"
) as file:

    file.write("EXPLAINABLE AI REPORT\n")
    file.write("======================\n\n")

    file.write("Top 20 Features Influencing Model Predictions:\n\n")

    file.write(
        importance_df.head(20).to_string(index=False)
    )

print("\nAll SHAP Charts Saved Successfully!")

print("\n========== EXPLAINABLE AI COMPLETED ==========")
