
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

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

print("\n========== MODEL EVALUATION STARTED ==========\n")

# Load saved data and model
saved_data = joblib.load("models/preprocessed_data.joblib")
model = joblib.load("models/best_model.joblib")

X_test = saved_data["X_test"]
y_test = saved_data["y_test"]

# Predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# Evaluation metrics
metrics = {
    "Accuracy": accuracy_score(y_test, y_pred),
    "Precision": precision_score(y_test, y_pred, zero_division=0),
    "Recall": recall_score(y_test, y_pred, zero_division=0),
    "F1 Score": f1_score(y_test, y_pred, zero_division=0),
    "ROC-AUC": roc_auc_score(y_test, y_prob)
}

print("MODEL PERFORMANCE")
print("-----------------")

for name, value in metrics.items():
    print(f"{name}: {value:.4f}")

# Save metrics
pd.DataFrame(
    list(metrics.items()),
    columns=["Metric", "Score"]
).to_csv("results/model_evaluation_metrics.csv", index=False)

# Classification report
report = classification_report(
    y_test,
    y_pred,
    target_names=["On Time", "Late"],
    zero_division=0
)

with open("results/classification_report.txt", "w") as f:
    f.write("LATE DELIVERY RISK - CLASSIFICATION REPORT\n\n")
    f.write(report)
    f.write("\n\nMODEL METRICS\n")

    for name, value in metrics.items():
        f.write(f"{name}: {value:.4f}\n")

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["On Time", "Late"],
    yticklabels=["On Time", "Late"]
)

plt.title("Late Delivery Risk - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("results/evaluation_confusion_matrix.png", dpi=300)
plt.close()

# ROC curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.figure(figsize=(7, 5))
plt.plot(
    fpr,
    tpr,
    label=f"ROC-AUC = {metrics['ROC-AUC']:.3f}"
)
plt.plot([0, 1], [0, 1], linestyle="--")

plt.title("Late Delivery Risk - ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.tight_layout()
plt.savefig("results/evaluation_roc_curve.png", dpi=300)
plt.close()

print("\nEvaluation report saved successfully!")
print("Files saved inside results folder.")
print("\n========== MODEL EVALUATION COMPLETED ==========")
