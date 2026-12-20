
from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px
import joblib

# --------------------------------------------------
# CUSTOMER RETENTION ANALYTICS DASHBOARD
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "European_Bank.csv"
MODEL_FILE = BASE_DIR / "models" / "best_churn_model.joblib"
OUTPUT_DIR = BASE_DIR / "outputs"

st.set_page_config(
    page_title="Customer Retention Analytics",
    page_icon="📊",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM DESIGN
# --------------------------------------------------

st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
.block-container {
    padding-top: 1.5rem;
}
[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e5e7eb;
}
h1, h2, h3 {
    color: #14213d;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD DATA AND MODEL
# --------------------------------------------------

@st.cache_data
def load_data():
    return pd.read_csv(DATA_FILE)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)

if not DATA_FILE.exists():
    st.error("Dataset not found. Check the data folder.")
    st.stop()

if not MODEL_FILE.exists():
    st.error("Trained model not found. Train the model first.")
    st.stop()

df = load_data()
model = load_model()

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("📊 Retention Analytics")
st.sidebar.caption("Customer intelligence dashboard")

page = st.sidebar.radio(
    "Navigation",
    [
        "Executive Overview",
        "Customer Engagement",
        "Product Analysis",
        "Geographic Insights",
        "Churn Prediction",
        "Retention Priority List"
    ]
)

st.sidebar.markdown("---")
st.sidebar.subheader("Customer Filters")

geographies = sorted(df["Geography"].dropna().unique())
selected_geographies = st.sidebar.multiselect(
    "Geography",
    geographies,
    default=geographies
)

selected_status = st.sidebar.selectbox(
    "Customer Status",
    ["All", "Retained", "Exited"]
)

filtered_df = df[
    df["Geography"].isin(selected_geographies)
].copy()

if selected_status == "Retained":
    filtered_df = filtered_df[filtered_df["Exited"] == 0]
elif selected_status == "Exited":
    filtered_df = filtered_df[filtered_df["Exited"] == 1]

st.sidebar.markdown("---")
st.sidebar.caption("Project: Customer Retention Analytics")
st.sidebar.caption("Machine Learning: Random Forest")

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("Customer Engagement & Product Utilization")
st.subheader("Analytics for Customer Retention Strategy")

st.markdown(
    "Understand customer behaviour, identify churn patterns "
    "and support data-driven retention decisions."
)

st.markdown("---")

# --------------------------------------------------
# EXECUTIVE OVERVIEW
# --------------------------------------------------

if page == "Executive Overview":

    st.header("Executive Overview")

    total = len(filtered_df)
    exited = int(filtered_df["Exited"].sum())
    retained = total - exited

    churn_rate = exited / total * 100 if total else 0
    retention_rate = retained / total * 100 if total else 0

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Customers", f"{total:,}")
    c2.metric("Retained Customers", f"{retained:,}")
    c3.metric("Exited Customers", f"{exited:,}")
    c4.metric("Churn Rate", f"{churn_rate:.2f}%")

    st.markdown("---")

    left, right = st.columns(2)

    with left:
        st.subheader("Customer Retention Distribution")

        status_data = pd.DataFrame({
            "Status": ["Retained", "Exited"],
            "Customers": [retained, exited]
        })

        fig = px.pie(
            status_data,
            names="Status",
            values="Customers",
            hole=0.55,
            title="Retention vs Churn"
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Churn by Geography")

        geo_data = (
            filtered_df.groupby("Geography")["Exited"]
            .mean()
            .mul(100)
            .reset_index(name="Churn Rate")
        )

        fig = px.bar(
            geo_data,
            x="Geography",
            y="Churn Rate",
            color="Geography",
            title="Geographical Churn Rate"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Customer Dataset Preview")
    st.dataframe(filtered_df.head(15), use_container_width=True)

# --------------------------------------------------
# CUSTOMER ENGAGEMENT
# --------------------------------------------------

elif page == "Customer Engagement":

    st.header("Customer Engagement Analysis")

    engagement = (
        filtered_df.groupby("IsActiveMember")
        .agg(
            Customers=("Exited", "size"),
            Churn_Rate=("Exited", "mean")
        )
        .reset_index()
    )

    engagement["Status"] = engagement["IsActiveMember"].map({
        1: "Active",
        0: "Inactive"
    })

    engagement["Churn Rate"] *= 100

    fig = px.bar(
        engagement,
        x="Status",
        y="Churn Rate",
        color="Status",
        text_auto=".2f",
        title="Churn Rate: Active vs Inactive Customers"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Engagement Summary")

    st.dataframe(
        engagement[["Status", "Customers", "Churn Rate"]],
        use_container_width=True
    )

    inactive = filtered_df[
        filtered_df["IsActiveMember"] == 0
    ]

    st.metric(
        "Inactive Customers",
        f"{len(inactive):,}"
    )

    st.info(
        "Inactive customers show a higher observed churn rate "
        "in this dataset. Engagement is an important retention "
        "signal, but this association does not prove causation."
    )

# --------------------------------------------------
# PRODUCT ANALYSIS
# --------------------------------------------------

elif page == "Product Analysis":

    st.header("Product Utilization Analysis")

    product_data = (
        filtered_df.groupby("NumOfProducts")
        .agg(
            Customers=("Exited", "size"),
            Churn_Rate=("Exited", "mean")
        )
        .reset_index()
    )

    product_data["Churn Rate"] = (
        product_data["Churn_Rate"] * 100
    )

    fig = px.bar(
        product_data,
        x="NumOfProducts",
        y="Churn Rate",
        text_auto=".2f",
        color="NumOfProducts",
        title="Churn Rate by Number of Products"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Product Segment Details")

    st.dataframe(
        product_data[
            ["NumOfProducts", "Customers", "Churn Rate"]
        ],
        use_container_width=True
    )

    st.info(
        "Review product segments alongside their customer counts. "
        "Small segments may have unstable churn percentages."
    )

    card_data = (
        filtered_df.groupby("HasCrCard")["Exited"]
        .mean()
        .mul(100)
        .reset_index(name="Churn Rate")
    )

    card_data["Card Status"] = card_data["HasCrCard"].map({
        1: "Has Credit Card",
        0: "No Credit Card"
    })

    fig = px.bar(
        card_data,
        x="Card Status",
        y="Churn Rate",
        title="Churn Rate by Credit Card Ownership"
    )

    st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# GEOGRAPHIC INSIGHTS
# --------------------------------------------------

elif page == "Geographic Insights":

    st.header("Geographic Customer Insights")

    geo_data = (
        filtered_df.groupby("Geography")
        .agg(
            Customers=("Exited", "size"),
            Exited=("Exited", "sum"),
            Average_Balance=("Balance", "mean")
        )
        .reset_index()
    )

    geo_data["Churn Rate"] = (
        geo_data["Exited"] / geo_data["Customers"] * 100
    )

    left, right = st.columns(2)

    with left:
        fig = px.bar(
            geo_data,
            x="Geography",
            y="Churn Rate",
            color="Geography",
            title="Churn Rate by Country"
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        fig = px.bar(
            geo_data,
            x="Geography",
            y="Customers",
            color="Geography",
            title="Customer Distribution"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Geographic Performance")

    st.dataframe(
        geo_data.round(2),
        use_container_width=True
    )

# --------------------------------------------------
# CHURN PREDICTION
# --------------------------------------------------

elif page == "Churn Prediction":

    st.header("Individual Customer Churn Prediction")

    st.write(
        "Enter customer information to estimate churn probability."
    )

    with st.form("prediction_form"):

        col1, col2, col3 = st.columns(3)

        with col1:
            credit_score = st.number_input(
                "Credit Score", 300, 900, 650
            )

            geography = st.selectbox(
                "Geography", ["France", "Germany", "Spain"]
            )

            gender = st.selectbox(
                "Gender", ["Male", "Female"]
            )

            age = st.number_input(
                "Age", 18, 100, 40
            )

        with col2:
            tenure = st.number_input(
                "Tenure (Years)", 0, 10, 5
            )

            balance = st.number_input(
                "Account Balance", min_value=0.0, value=50000.0
            )

            products = st.selectbox(
                "Number of Products", [1, 2, 3, 4]
            )

            credit_card = st.selectbox(
                "Has Credit Card", [1, 0],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

        with col3:
            active = st.selectbox(
                "Active Member", [1, 0],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

            salary = st.number_input(
                "Estimated Salary",
                min_value=0.0,
                value=75000.0
            )

        submitted = st.form_submit_button(
            "Predict Churn Risk",
            use_container_width=True
        )

    if submitted:

        customer = pd.DataFrame([{
            "CreditScore": credit_score,
            "Geography": geography,
            "Gender": gender,
            "Age": age,
            "Tenure": tenure,
            "Balance": balance,
            "NumOfProducts": products,
            "HasCrCard": credit_card,
            "IsActiveMember": active,
            "EstimatedSalary": salary
        }])

        probability = model.predict_proba(customer)[0][1]

        prediction = int(probability >= 0.5)

        st.markdown("---")
        st.subheader("Prediction Result")

        a, b = st.columns(2)

        a.metric(
            "Estimated Churn Probability",
            f"{probability * 100:.2f}%"
        )

        b.metric(
            "Predicted Outcome",
            "Likely to Exit" if prediction else "Likely to Stay"
        )

        if probability >= 0.70:
            st.error("High predicted churn risk")
        elif probability >= 0.40:
            st.warning("Moderate predicted churn risk")
        else:
            st.success("Low predicted churn risk")

        st.caption(
            "This is a model-based estimate, not a guarantee "
            "of future customer behaviour. Risk bands are "
            "illustrative and use a fixed probability threshold."
        )

# --------------------------------------------------
# RETENTION PRIORITY LIST
# --------------------------------------------------

elif page == "Retention Priority List":

    st.header("High-Balance Inactive Customers")

    priority = filtered_df[
        (filtered_df["Balance"] > 0) &
        (filtered_df["IsActiveMember"] == 0)
    ].copy()

    priority = priority.sort_values(
        "Balance",
        ascending=False
    )

    c1, c2 = st.columns(2)

    c1.metric("Priority Customers", f"{len(priority):,}")

    c2.metric(
        "Combined Account Balance",
        f"{priority['Balance'].sum():,.2f}"
    )

    st.markdown("---")

    st.write(
        "Customers with positive balances and inactive status. "
        "This is a screening list, not a confirmed churn-risk list."
    )

    st.dataframe(
        priority[
            [
                "CustomerId",
                "Geography",
                "Age",
                "Balance",
                "NumOfProducts",
                "IsActiveMember",
                "Exited"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )

    csv = priority.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Priority Customer List",
        data=csv,
        file_name="retention_priority_customers.csv",
        mime="text/csv"
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")
st.caption(
    "Customer Engagement & Product Utilization Analytics | "
    "Machine Learning Powered Retention Strategy"
)
