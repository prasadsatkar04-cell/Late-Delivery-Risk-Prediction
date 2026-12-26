
# Machine Learning-Based Late Delivery Risk Prediction

## Project Overview

This project uses Machine Learning to predict the risk of late deliveries in global supply chain operations.

The system analyzes historical supply chain data and identifies orders that may have a higher possibility of late delivery.

It helps supply chain managers monitor risky orders, understand delivery patterns and make better operational decisions.

## Objectives

- Predict late delivery risk using Machine Learning.
- Analyze shipping and regional delivery patterns.
- Identify high-risk orders.
- Provide business recommendations.
- Build an interactive analytics dashboard.

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Plotly
- Scikit-learn
- XGBoost
- SHAP
- Streamlit

## Machine Learning Models

- Logistic Regression
- Random Forest
- XGBoost

The models are compared using Accuracy, Precision, Recall, F1 Score and ROC-AUC.

## Project Features

1. Data Cleaning and Preprocessing
2. Exploratory Data Analysis
3. Feature Engineering
4. Machine Learning Model Training
5. Model Evaluation
6. Explainable AI using SHAP
7. Late Delivery Risk Prediction
8. Interactive Streamlit Dashboard
9. Business Recommendations

## Dashboard Pages

- Supply Chain Overview
- Order Risk Prediction
- Business Recommendations

## Dataset

DataCo Smart Supply Chain Dataset.

The dataset contains historical order, shipping, customer and product information.

Target variable: `Late_delivery_risk`

- 0 = No late delivery risk
- 1 = Late delivery risk

## Project Structure

```text
Late_Delivery_Risk_Prediction/
│
├── data/
├── models/
├── notebooks/
├── pages/
├── results/
├── src/
├── tests/
├── assets/
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Move into the project folder:

```bash
cd Late_Delivery_Risk_Prediction
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the dashboard:

```bash
streamlit run app.py
```

## Expected Outcome

The system generates late delivery risk predictions and provides an interactive dashboard for analyzing supply chain operations.

## Disclaimer

This is an academic and portfolio project developed using a public historical dataset. Predictions are experimental and should not be treated as verified live shipment outcomes.
