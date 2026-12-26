
import streamlit as st
import pandas as pd
import plotly.express as px
import os

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Supply Chain Risk Intelligence",
    page_icon="📦",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.stApp {
    background-color: #0b1220;
    color: white;
}
h1, h2, h3 {
    color: #e2e8f0;
}
[data-testid="stMetric"] {
    background-color: #172337;
    padding: 18px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ----------------

st.title("📦 Supply Chain Risk Intelligence")
st.caption("Machine Learning Based Late Delivery Risk Prediction")

# ---------------- LOAD DATA ----------------

DATA_PATH = "results/delivery_risk_predictions.csv"

if not os.path.exists(DATA_PATH):
    st.error("Prediction file not found. Run src/predict_risk.py first.")
    st.stop()

df = pd.read_csv(DATA_PATH, encoding="latin1")

# ---------------- SIDEBAR ----------------

st.sidebar.title("Dashboard Filters")

if "Shipping Mode" in df.columns:
    shipping_modes = sorted(df["Shipping Mode"].dropna().unique())
    selected_modes = st.sidebar.multiselect(
        "Shipping Mode",
        shipping_modes,
        default=shipping_modes
    )
    df = df[df["Shipping Mode"].isin(selected_modes)]

if "Market" in df.columns:
    markets = sorted(df["Market"].dropna().unique())
    selected_markets = st.sidebar.multiselect(
        "Market",
        markets,
        default=markets
    )
    df = df[df["Market"].isin(selected_markets)]

if "Risk Category" in df.columns:
    categories = ["Low", "Medium", "High"]
    selected_risks = st.sidebar.multiselect(
        "Risk Category",
        categories,
        default=categories
    )
    df = df[df["Risk Category"].isin(selected_risks)]

# ---------------- METRICS ----------------

total_orders = len(df)

high_risk = (
    (df["Risk Category"] == "High").sum()
    if "Risk Category" in df.columns else 0
)

medium_risk = (
    (df["Risk Category"] == "Medium").sum()
    if "Risk Category" in df.columns else 0
)

low_risk = (
    (df["Risk Category"] == "Low").sum()
    if "Risk Category" in df.columns else 0
)

risk_percentage = (
    high_risk / total_orders * 100
    if total_orders > 0 else 0
)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Orders", f"{total_orders:,}")
col2.metric("High Risk Orders", f"{high_risk:,}")
col3.metric("Medium Risk Orders", f"{medium_risk:,}")
col4.metric("High Risk %", f"{risk_percentage:.2f}%")

st.divider()

# ---------------- RISK DISTRIBUTION ----------------

st.subheader("Delivery Risk Distribution")

if "Risk Category" in df.columns:
    risk_data = (
        df["Risk Category"]
        .value_counts()
        .reindex(["Low", "Medium", "High"], fill_value=0)
        .reset_index()
    )
    risk_data.columns = ["Risk Category", "Orders"]

    fig = px.pie(
        risk_data,
        names="Risk Category",
        values="Orders",
        hole=0.55,
        title="Order Risk Distribution"
    )
    st.plotly_chart(fig, use_container_width=True)

st.divider()

# ---------------- SHIPPING MODE ANALYSIS ----------------

st.subheader("Shipping Mode Analysis")

if {"Shipping Mode", "Risk Category"}.issubset(df.columns):
    shipping_data = (
        df.groupby(["Shipping Mode", "Risk Category"])
        .size()
        .reset_index(name="Orders")
    )

    fig2 = px.bar(
        shipping_data,
        x="Shipping Mode",
        y="Orders",
        color="Risk Category",
        barmode="group",
        title="Risk by Shipping Mode"
    )

    st.plotly_chart(fig2, use_container_width=True)

# ---------------- MARKET ANALYSIS ----------------

st.subheader("Market-wise Risk Analysis")

if {"Market", "Risk Category"}.issubset(df.columns):
    market_data = (
        df.groupby(["Market", "Risk Category"])
        .size()
        .reset_index(name="Orders")
    )

    fig3 = px.bar(
        market_data,
        x="Market",
        y="Orders",
        color="Risk Category",
        barmode="stack",
        title="Delivery Risk Across Markets"
    )

    st.plotly_chart(fig3, use_container_width=True)

st.divider()

# ---------------- ORDER TABLE ----------------

st.subheader("Order-Level Risk Details")

display_columns = [
    col for col in [
        "Order Id",
        "Shipping Mode",
        "Market",
        "Order Region",
        "Risk Probability",
        "Risk Category",
        "Priority",
        "Predicted Delivery Status"
    ]
    if col in df.columns
]

st.dataframe(
    df[display_columns],
    use_container_width=True,
    hide_index=True
)

# ---------------- RECOMMENDATIONS ----------------

st.subheader("Business Recommendations")

st.markdown("""
- **High Risk:** Give immediate attention to high-risk orders.
- **Medium Risk:** Monitor shipment progress regularly.
- **Low Risk:** Continue normal delivery operations.
- **Shipping Analysis:** Review shipping modes with higher predicted risk.
- **Regional Analysis:** Focus on regions with more high-risk orders.
""")

st.caption("Developed as a Machine Learning Supply Chain Analytics Project.")

