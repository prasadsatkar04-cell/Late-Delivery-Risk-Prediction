
import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="Order Risk Prediction",
    page_icon="🚚",
    layout="wide"
)

st.title("🚚 Order Delivery Risk Prediction")
st.write("Predict the possibility of late delivery using machine learning.")

MODEL_PATH = "models/best_model.joblib"
PREPROCESSOR_PATH = "models/preprocessor.joblib"
DATA_PATH = "data/engineered_supply_chain.csv"

if not all(os.path.exists(p) for p in [
    MODEL_PATH, PREPROCESSOR_PATH, DATA_PATH
]):
    st.error("Required model or data files are missing.")
    st.stop()

model = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)
data = pd.read_csv(DATA_PATH, encoding="latin1")

# Same columns excluded during model training
drop_columns = [
    "Late_delivery_risk",
    "Days for shipping (real)",
    "Delivery Status",
    "Order Status",
    "Order Id",
    "Order Item Id",
    "Customer Id",
    "Product Card Id",
    "Order Customer Id",
    "Customer Email",
    "Customer Fname",
    "Customer Lname",
    "Customer Password",
    "Customer Street",
    "Customer Zipcode",
    "Product Description",
    "Product Image",
    "shipping date (DateOrders)",
    "order date (DateOrders)",
    "Profit Margin",
    "Order Profit Per Order",
    "Benefit per order",
    "Order Item Profit Ratio"
]

# Keep the same input columns used during training
input_data = data.drop(
    columns=drop_columns,
    errors="ignore"
)

numeric_columns = input_data.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_columns = input_data.select_dtypes(
    include=["object", "category", "string"]
).columns.tolist()

st.subheader("Enter Order Information")

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Shipping Information")

        shipping_mode = st.selectbox(
            "Shipping Mode",
            sorted(data["Shipping Mode"].dropna().unique())
        )

        market = st.selectbox(
            "Market",
            sorted(data["Market"].dropna().unique())
        )

        order_region = st.selectbox(
            "Order Region",
            sorted(data["Order Region"].dropna().unique())
        )

        order_country = st.selectbox(
            "Order Country",
            sorted(data["Order Country"].dropna().unique())
        )

    with col2:
        st.markdown("### Order Information")

        quantity = st.number_input(
            "Order Item Quantity",
            min_value=1,
            max_value=100,
            value=1
        )

        sales = st.number_input(
            "Sales",
            min_value=0.0,
            value=100.0
        )

        discount = st.number_input(
            "Order Item Discount",
            min_value=0.0,
            value=0.0
        )

        scheduled_days = st.number_input(
            "Days for Shipping (Scheduled)",
            min_value=1,
            max_value=30,
            value=3
        )

    submitted = st.form_submit_button(
        "Predict Delivery Risk",
        use_container_width=True
    )

if submitted:

    # Start with a real row to preserve all training features
    sample = data.iloc[[0]].copy()

    sample["Shipping Mode"] = shipping_mode
    sample["Market"] = market
    sample["Order Region"] = order_region
    sample["Order Country"] = order_country

    if "Order Item Quantity" in sample.columns:
        sample["Order Item Quantity"] = quantity

    if "Sales" in sample.columns:
        sample["Sales"] = sales

    if "Order Item Discount" in sample.columns:
        sample["Order Item Discount"] = discount

    if "Days for shipping (Scheduled)" in sample.columns:
        sample["Days for shipping (Scheduled)"] = scheduled_days

    # Recalculate engineered features
    if "Shipping Pressure Index" in sample.columns:
        sample["Shipping Pressure Index"] = (
            quantity / scheduled_days
        )

    if "Order Value Per Item" in sample.columns:
        sample["Order Value Per Item"] = sales / quantity

    if "Discount Pressure" in sample.columns:
        sample["Discount Pressure"] = (
            discount / sales if sales > 0 else 0
        )

    prediction_input = sample.drop(
        columns=drop_columns,
        errors="ignore"
    )

    try:
        transformed = preprocessor.transform(prediction_input)

        probability = model.predict_proba(transformed)[0][1]
        prediction = int(probability >= 0.5)

        st.divider()
        st.subheader("Prediction Result")

        st.metric(
            "Late Delivery Risk Probability",
            f"{probability * 100:.2f}%"
        )

        if probability >= 0.70:
            st.error("HIGH RISK – Immediate attention required.")
        elif probability >= 0.40:
            st.warning("MEDIUM RISK – Monitor this order.")
        else:
            st.success("LOW RISK – Normal monitoring.")

        st.write(
            "**Model Prediction:**",
            "Late Delivery Risk" if prediction == 1
            else "No Late Delivery Risk"
        )

    except Exception as e:
        st.error(f"Prediction failed: {e}")
