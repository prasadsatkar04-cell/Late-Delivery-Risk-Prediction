
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve
)

# ---------- PROJECT PATHS ----------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULT_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

DATA_PATH = os.path.join(
    MODEL_DIR, "preprocessed_data.joblib"
)

print("\n========== MODEL TRAINING STARTED ==========\n")

# ---------- LOAD PREPROCESSED DATA ----------
data = joblib.load(DATA_PATH)

X_train = data["X_train"]
X_test = data["X_test"]

y_train = data["y_train"]
y_test = data["y_test"]

feature_names = data["feature_names"]

print("Training Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# ---------- CLASS WEIGHT ----------
class_counts = np.bincount(y_train)

class_weight_ratio = class_counts[0] / class_counts[1]

# ---------- DEFINE MODELS ----------
models = {

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        solver="lbfgs",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_split=5,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=250,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=class_weight_ratio,
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=-1,
        random_state=42
    )
}

# ---------- TRAIN AND EVALUATE ----------
results = []
trained_models = {}

for name, model in models.items():

    print("\n====================================")
    print("Training:", name)
    print("====================================")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    auc = roc_auc_score(y_test, probabilities)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": auc
    })

    trained_models[name] = model

    # Save individual model
    filename = name.lower().replace(" ", "_") + ".joblib"

    joblib.dump(
        model,
        os.path.join(MODEL_DIR, filename),
        compress=3
    )

    print("\nModel:", name)
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC AUC:", round(auc, 4))

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["On Time", "Late"],
            zero_division=0
        )
    )

# ---------- SAVE COMPARISON ----------
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="ROC AUC",
    ascending=False
)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

results_df.to_csv(
    os.path.join(RESULT_DIR, "model_comparison.csv"),
    index=False
)

# ---------- SELECT BEST MODEL ----------
best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

best_filename = (
    best_model_name.lower().replace(" ", "_") + ".joblib"
)

# Save best model separately
joblib.dump(
    best_model,
    os.path.join(MODEL_DIR, "best_model.joblib"),
    compress=3
)

print("\nBest Model:", best_model_name)

# ---------- BEST MODEL PREDICTIONS ----------
best_predictions = best_model.predict(X_test)

best_probabilities = best_model.predict_proba(X_test)[:, 1]

# ---------- CONFUSION MATRIX ----------
cm = confusion_matrix(y_test, best_predictions)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["On Time", "Late"],
    yticklabels=["On Time", "Late"]
)

plt.title("Best Model - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()

plt.savefig(
    os.path.join(RESULT_DIR, "confusion_matrix.png")
)

plt.close()

# ---------- ROC CURVE ----------
plt.figure(figsize=(8, 6))

for name, model in trained_models.items():

    probabilities = model.predict_proba(X_test)[:, 1]

    fpr, tpr, thresholds = roc_curve(
        y_test, probabilities
    )

    auc = roc_auc_score(y_test, probabilities)

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC = {auc:.3f})"
    )

plt.plot([0, 1], [0, 1], linestyle="--")

plt.title("ROC Curve - Model Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(RESULT_DIR, "roc_curve.png")
)

plt.close()

# ---------- FEATURE IMPORTANCE ----------
if hasattr(best_model, "feature_importances_"):

    importance = best_model.feature_importances_

elif hasattr(best_model, "coef_"):

    importance = np.abs(best_model.coef_[0])

else:
    importance = None

if importance is not None:

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    ).head(20)

    importance_df.to_csv(
        os.path.join(RESULT_DIR, "feature_importance.csv"),
        index=False
    )

    plt.figure(figsize=(10, 8))

    sns.barplot(
        data=importance_df,
        x="Importance",
        y="Feature"
    )

    plt.title("Top 20 Important Features")
    plt.tight_layout()

    plt.savefig(
        os.path.join(RESULT_DIR, "feature_importance.png")
    )

    plt.close()

# ---------- SAVE BEST MODEL REPORT ----------
with open(
    os.path.join(RESULT_DIR, "best_model_report.txt"),
    "w",
    encoding="utf-8"
) as file:

    file.write("MACHINE LEARNING MODEL REPORT\n")
    file.write("==============================\n")

    file.write(f"\nBest Model: {best_model_name}\n")

    file.write("\nMODEL COMPARISON:\n")
    file.write(results_df.to_string(index=False))

    file.write("\n\nBEST MODEL CLASSIFICATION REPORT:\n")

    file.write(
        classification_report(
            y_test,
            best_predictions,
            target_names=["On Time", "Late"],
            zero_division=0
        )
    )

print("\nModel Comparison Saved!")
print("Best Model Saved!")
print("Confusion Matrix Saved!")
print("ROC Curve Saved!")
print("Feature Importance Saved!")

print("\n========== MODEL TRAINING COMPLETED ==========")
