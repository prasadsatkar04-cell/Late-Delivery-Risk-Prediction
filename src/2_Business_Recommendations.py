
import streamlit as st
import pandas as pd
import plotly.express as px
import os

st.set_page_config(
    page_title="Business Recommendations",
    page_icon="💡",
    layout="wide"
)

st.title("💡 Business Recommendations & Action Panel")
st.caption("Data-driven actions to reduce late delivery risk.")

DATA_PATH = "results/delivery_risk_predictions.csv"

if not os.path.exists(DATA_PATH):
    st.error("Prediction data not found. Run src/predict_risk.py first.")
    st.stop()

df = pd.read_csv(DATA_PATH, encoding="latin1")

if "Risk Category" not in df.columns:
    st.error("Risk Category column is missing.")
    st.stop()

# ---------------- METRICS ----------------

total = len(df)
high = (df["Risk Category"] == "High").sum()
medium = (df["Risk Category"] == "Medium").sum()
low = (df["Risk Category"] == "Low").sum()

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Orders", f"{total:,}")
c2.metric("High Risk", f"{high:,}")
c3.metric("Medium Risk", f"{medium:,}")
c4.metric("Low Risk", f"{low:,}")

st.divider()

# ---------------- HIGH RISK ORDERS ----------------

st.subheader("🚨 Orders Requiring Immediate Attention")

high_risk_df = df[
    df["Risk Category"] == "High"
].copy()

if not high_risk_df.empty:

    columns = [
        c for c in [
            "Shipping Mode",
            "Market",
            "Order Region",
            "Risk Probability",
            "Priority"
        ]
        if c in high_risk_df.columns
    ]

    st.dataframe(
        high_risk_df[columns].head(100),
        use_container_width=True,
        hide_index=True
    )

else:
    st.success("No high-risk orders found.")

st.divider()

# ---------------- SHIPPING MODE ----------------

st.subheader("📦 Shipping Mode Performance")

if "Shipping Mode" in df.columns:

    shipping = (
        df.groupby("Shipping Mode")["Risk Probability"]
        .mean()
        .mul(100)
        .reset_index(name="Average Risk %")
        .sort_values("Average Risk %", ascending=False)
    )

    fig = px.bar(
        shipping,
        x="Shipping Mode",
        y="Average Risk %",
        title="Average Predicted Risk by Shipping Mode",
        text_auto=".2f"
    )

    st.plotly_chart(fig, use_container_width=True)

st.divider()

# ---------------- REGIONAL ANALYSIS ----------------

st.subheader("🌍 Regions Requiring Attention")

if "Order Region" in df.columns:

    region = (
        df.groupby("Order Region")
        .agg(
            Total_Orders=("Risk Category", "size"),
            High_Risk_Orders=(
                "Risk Category",
                lambda x: (x == "High").sum()
            )
        )
        .reset_index()
    )

    region["High Risk %"] = (
        region["High_Risk_Orders"]
        / region["Total_Orders"] * 100
    )

    region = region.sort_values(
        "High Risk %",
        ascending=False
    )

    fig2 = px.bar(
        region.head(15),
        x="Order Region",
        y="High Risk %",
        title="Top 15 Regions by High-Risk Order Percentage",
        text_auto=".2f"
    )

    st.plotly_chart(fig2, use_container_width=True)

st.divider()

# ---------------- ACTION PLAN ----------------

st.subheader("🎯 Recommended Business Actions")

if high > 0:
    st.error(
        f"Immediate Action: Review {high:,} high-risk orders. "
        "Contact logistics partners and monitor shipment progress."
    )

if medium > 0:
    st.warning(
        f"Monitoring Action: Track {medium:,} medium-risk orders "
        "and review possible shipping bottlenecks."
    )

if low > 0:
    st.success(
        f"Normal Operations: Continue standard monitoring for "
        f"{low:,} low-risk orders."
    )

st.info("""
**Management Suggestions**

1. Review shipping routes with high predicted risk.
2. Monitor regions with repeated delivery-risk patterns.
3. Coordinate with logistics partners.
4. Prioritize high-risk orders for follow-up.
5. Review model predictions against actual delivery outcomes.
""")

st.caption(
    "Business recommendations are based on historical model predictions."
)
