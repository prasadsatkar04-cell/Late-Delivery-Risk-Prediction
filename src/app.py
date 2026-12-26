
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Supply Chain Intelligence",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# PROFESSIONAL CSS
# =====================================================

st.markdown("""
<style>

.stApp {
    background: #0b1120;
    color: #e5e7eb;
}

[data-testid="stSidebar"] {
    background: #111c30;
    border-right: 1px solid #26364f;
}

[data-testid="stSidebar"] * {
    color: #e2e8f0 !important;
}

.main .block-container {
    padding: 2rem 2.5rem;
    max-width: 1500px;
}

h1 {
    color: #f8fafc !important;
    font-weight: 800 !important;
}

h2, h3 {
    color: #e2e8f0 !important;
}

p, label {
    color: #aebdd0;
}

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #17263d, #132036);
    border: 1px solid #2a3d59;
    padding: 22px;
    border-radius: 14px;
}

[data-testid="stMetricLabel"] {
    color: #aebdd0 !important;
}

[data-testid="stMetricValue"] {
    color: #ffffff !important;
    font-size: 30px;
    font-weight: 800;
}

[data-testid="stMetricDelta"] {
    color: #2dd4bf !important;
}

.stSelectbox, .stMultiSelect {
    border-radius: 10px;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #26364f;
    border-radius: 12px;
}

hr {
    border-color: #293b55;
}

section[data-testid="stMain"] {
    background: #0b1120;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# DATA LOADING
# =====================================================

DATA_PATH = "results/delivery_risk_predictions.csv"

if not os.path.exists(DATA_PATH):
    st.error("Prediction dataset not found. Run src/predict_risk.py first.")
    st.stop()

@st.cache_data
def load_data(path):
    data = pd.read_csv(path, encoding="latin1", low_memory=False)
    data.columns = data.columns.str.strip()

    if "Risk Category" not in data.columns:
        raise ValueError("Risk Category column is missing.")

    return data

try:
    df = load_data(DATA_PATH)
except Exception as e:
    st.error(f"Unable to load dataset: {e}")
    st.stop()

# Normalize risk labels
df["Risk Category"] = (
    df["Risk Category"].astype(str).str.strip().str.title()
)

# Standardize known labels
df["Risk Category"] = df["Risk Category"].replace({
    "Low": "Low Risk",
    "Medium": "Medium Risk",
    "High": "High Risk"
})

# =====================================================
# HEADER
# =====================================================

st.markdown("""
<h1>📦 Supply Chain Intelligence</h1>
<p style='font-size:17px;color:#94a3b8;'>
Machine Learning Based Late Delivery Risk Prediction
</p>
""", unsafe_allow_html=True)

st.markdown("---")

# =====================================================
# SIDEBAR FILTERS
# =====================================================

st.sidebar.markdown("## ⚙️ Dashboard Controls")
st.sidebar.caption("Filter supply chain performance")

filtered_df = df.copy()

if "Shipping Mode" in df.columns:
    shipping_options = sorted(df["Shipping Mode"].dropna().unique())

    selected_shipping = st.sidebar.multiselect(
        "Shipping Mode",
        shipping_options,
        default=shipping_options
    )

    filtered_df = filtered_df[
        filtered_df["Shipping Mode"].isin(selected_shipping)
    ]

if "Market" in df.columns:
    market_options = sorted(df["Market"].dropna().unique())

    selected_market = st.sidebar.multiselect(
        "Market",
        market_options,
        default=market_options
    )

    filtered_df = filtered_df[
        filtered_df["Market"].isin(selected_market)
    ]

risk_options = ["Low Risk", "Medium Risk", "High Risk"]

available_risks = [
    r for r in risk_options
    if r in filtered_df["Risk Category"].unique()
]

selected_risks = st.sidebar.multiselect(
    "Delivery Risk Level",
    risk_options,
    default=available_risks
)

filtered_df = filtered_df[
    filtered_df["Risk Category"].isin(selected_risks)
]

st.sidebar.markdown("---")
st.sidebar.caption("Supply Chain Risk Intelligence")
st.sidebar.caption("Academic ML Project")

# =====================================================
# KPI METRICS
# =====================================================

total_orders = len(filtered_df)

high_risk = (
    filtered_df["Risk Category"] == "High Risk"
).sum()

medium_risk = (
    filtered_df["Risk Category"] == "Medium Risk"
).sum()

low_risk = (
    filtered_df["Risk Category"] == "Low Risk"
).sum()

high_risk_percentage = (
    high_risk / total_orders * 100
    if total_orders else 0
)

late_probability = (
    pd.to_numeric(
        filtered_df["Late Delivery Probability (%)"],
        errors="coerce"
    ).mean()
    if "Late Delivery Probability (%)" in filtered_df.columns
    and total_orders else 0
)

st.markdown("### Executive Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Total Orders",
    f"{total_orders:,}"
)

c2.metric(
    "High Risk Orders",
    f"{high_risk:,}"
)

c3.metric(
    "Medium Risk Orders",
    f"{medium_risk:,}"
)

c4.metric(
    "High Risk Rate",
    f"{high_risk_percentage:.2f}%"
)

st.markdown("---")

# =====================================================
# CHART CONFIGURATION
# =====================================================

chart_layout = dict(
    template="plotly_dark",
    paper_bgcolor="#111c30",
    plot_bgcolor="#111c30",
    font=dict(color="#e2e8f0"),
    margin=dict(l=25, r=25, t=65, b=25)
)

# =====================================================
# RISK DISTRIBUTION
# =====================================================

st.markdown("### 📊 Delivery Risk Distribution")

left, right = st.columns(2)

risk_counts = (
    filtered_df["Risk Category"]
    .value_counts()
    .reindex(risk_options, fill_value=0)
    .reset_index()
)

risk_counts.columns = ["Risk Category", "Orders"]

with left:
    fig = px.pie(
        risk_counts,
        names="Risk Category",
        values="Orders",
        hole=0.65,
        color="Risk Category",
        color_discrete_map={
            "Low Risk": "#14b8a6",
            "Medium Risk": "#f59e0b",
            "High Risk": "#ef4444"
        },
        title="Order Risk Breakdown"
    )

    fig.update_layout(**chart_layout)
    st.plotly_chart(fig, use_container_width=True)

with right:
    fig2 = px.bar(
        risk_counts,
        x="Risk Category",
        y="Orders",
        color="Risk Category",
        text_auto=",",
        color_discrete_map={
            "Low Risk": "#14b8a6",
            "Medium Risk": "#f59e0b",
            "High Risk": "#ef4444"
        },
        title="Risk Category Comparison"
    )

    fig2.update_layout(**chart_layout)
    st.plotly_chart(fig2, use_container_width=True)

st.markdown("---")

# =====================================================
# SHIPPING MODE ANALYSIS
# =====================================================

st.markdown("### 🚚 Shipping Performance Analysis")

if "Shipping Mode" in filtered_df.columns:

    shipping_data = (
        filtered_df.groupby("Shipping Mode")
        .agg(
            Total_Orders=("Risk Category", "size"),
            High_Risk_Orders=(
                "Risk Category",
                lambda x: (x == "High Risk").sum()
            )
        )
        .reset_index()
    )

    shipping_data["High Risk %"] = (
        shipping_data["High_Risk_Orders"]
        / shipping_data["Total_Orders"] * 100
    )

    fig3 = px.bar(
        shipping_data,
        x="Shipping Mode",
        y="High Risk %",
        color="Shipping Mode",
        text_auto=".2f",
        title="High Risk Percentage by Shipping Mode"
    )

    fig3.update_layout(**chart_layout)
    st.plotly_chart(fig3, use_container_width=True)

st.markdown("---")

# =====================================================
# MARKET ANALYSIS
# =====================================================

st.markdown("### 🌍 Market & Regional Analysis")

col1, col2 = st.columns(2)

if "Market" in filtered_df.columns:

    market_data = (
        filtered_df.groupby("Market")
        .agg(
            Total_Orders=("Risk Category", "size"),
            High_Risk_Orders=(
                "Risk Category",
                lambda x: (x == "High Risk").sum()
            )
        )
        .reset_index()
    )

    market_data["High Risk %"] = (
        market_data["High_Risk_Orders"]
        / market_data["Total_Orders"] * 100
    )

    with col1:
        fig4 = px.bar(
            market_data,
            x="Market",
            y="High Risk %",
            color="High Risk %",
            text_auto=".2f",
            title="High Risk by Market"
        )

        fig4.update_layout(**chart_layout)
        st.plotly_chart(fig4, use_container_width=True)

if "Order Region" in filtered_df.columns:

    region_data = (
        filtered_df.groupby("Order Region")
        .agg(
            Total_Orders=("Risk Category", "size"),
            High_Risk_Orders=(
                "Risk Category",
                lambda x: (x == "High Risk").sum()
            )
        )
        .reset_index()
    )

    region_data["High Risk %"] = (
        region_data["High_Risk_Orders"]
        / region_data["Total_Orders"] * 100
    )

    region_data = region_data.sort_values(
        "High Risk %",
        ascending=False
    ).head(12)

    with col2:
        fig5 = px.bar(
            region_data,
            x="High Risk %",
            y="Order Region",
            orientation="h",
            text_auto=".2f",
            title="Top High-Risk Regions"
        )

        fig5.update_layout(**chart_layout)
        st.plotly_chart(fig5, use_container_width=True)

st.markdown("---")

# =====================================================
# PROBABILITY ANALYSIS
# =====================================================

st.markdown("### 🎯 Delivery Risk Probability")

if "Late Delivery Probability (%)" in filtered_df.columns:

    probability_data = pd.to_numeric(
        filtered_df["Late Delivery Probability (%)"],
        errors="coerce"
    ).dropna()

    fig6 = px.histogram(
        probability_data,
        x="Late Delivery Probability (%)",
        nbins=30,
        title="Distribution of Predicted Delivery Risk",
        color_discrete_sequence=["#2dd4bf"]
    )

    fig6.update_layout(**chart_layout)
    st.plotly_chart(fig6, use_container_width=True)

st.markdown("---")

# =====================================================
# ORDER TABLE - SAFE COLUMNS ONLY
# =====================================================

st.markdown("### 📋 Order Risk Monitoring")

# Do not display customer passwords, emails or other PII
safe_columns = [
    "Type",
    "Shipping Mode",
    "Market",
    "Order Region",
    "Days for shipment (scheduled)",
    "Late Delivery Probability (%)",
    "Risk Category",
    "Risk Priority",
    "Predicted Delivery Status"
]

display_columns = [
    c for c in safe_columns
    if c in filtered_df.columns
]

if display_columns:

    st.dataframe(
        filtered_df[display_columns].head(500),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        f"Showing up to 500 of {total_orders:,} filtered orders."
    )

else:
    st.info("No displayable order fields found.")

# =====================================================
# BUSINESS RECOMMENDATIONS
# =====================================================

st.markdown("---")
st.markdown("### 💡 Management Insights")

if high_risk > 0:

    st.error(
        f"High Priority: Review {high_risk:,} high-risk orders "
        "and coordinate with logistics partners."
    )

if medium_risk > 0:

    st.warning(
        f"Monitoring Required: Track {medium_risk:,} medium-risk orders."
    )

if low_risk > 0:

    st.success(
        f"Normal Monitoring: {low_risk:,} orders are classified as low risk."
    )

st.info("""
**Recommended Actions**

1. Monitor high-risk orders regularly.
2. Review shipping modes with higher predicted risk.
3. Identify regions with repeated delivery-risk patterns.
4. Coordinate with logistics partners.
5. Compare predictions with actual delivery outcomes.
""")

# =====================================================
# FOOTER
# =====================================================

st.markdown("---")

st.markdown("""
<div style='text-align:center;color:#64748b;padding:15px;'>
    Supply Chain Risk Intelligence |
    Machine Learning Analytics Project |
    Academic Demonstration
</div>
""", unsafe_allow_html=True)
