import sqlite3
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="Customer Churn Analytics",
    page_icon="📊",
    layout="wide"
)

# -------------------------------
# LOAD DATA
# -------------------------------


@st.cache_data
def load_data():

    connection = sqlite3.connect(
        "data/customer_churn.db"
    )

    query = """
    SELECT
        c.customerID,
        c.gender,
        c.SeniorCitizen,
        c.Partner,
        c.Dependents,
        c.tenure,
        s.PhoneService,
        s.MultipleLines,
        s.InternetService,
        s.OnlineSecurity,
        s.OnlineBackup,
        s.DeviceProtection,
        s.TechSupport,
        s.StreamingTV,
        s.StreamingMovies,
        c.Contract,
        s.PaperlessBilling,
        s.PaymentMethod,
        s.MonthlyCharges,
        s.TotalCharges,
        c.Churn

    FROM customers c

    INNER JOIN customer_services s
    ON c.customerID = s.customerID
    """

    try:
        data = pd.read_sql_query(
            query,
            connection
        )
    finally:
        connection.close()

    return data

@st.cache_resource
def load_model():
    return joblib.load("models/best_churn_model.pkl")

df = load_data()
model = load_model()

# -------------------------------
# SIDEBAR
# -------------------------------

st.sidebar.title("📊 Churn Analytics")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard Overview",
        "Churn Analysis",
        "Customer Explorer",
        "ML Model Performance",
        "Predict Customer Churn"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("Customer Churn Analytics System")
st.sidebar.caption("Built with Python, SQL, ML & Streamlit")

# -------------------------------
# DASHBOARD OVERVIEW
# -------------------------------

if page == "Dashboard Overview":

    st.title("📊 Customer Churn Analytics")
    st.markdown(
        "Understand customer behavior and identify "
        "business opportunities through data analytics."
    )

    st.markdown("---")

    total_customers = len(df)
    churned = (df["Churn"] == "Yes").sum()
    retained = (df["Churn"] == "No").sum()
    churn_rate = (churned / total_customers) * 100
    avg_monthly = df["MonthlyCharges"].mean()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Customers", f"{total_customers:,}")
    col2.metric("Churned Customers", f"{churned:,}")
    col3.metric("Churn Rate", f"{churn_rate:.2f}%")
    col4.metric("Avg Monthly Charges", f"${avg_monthly:.2f}")

    st.markdown("---")

    left, right = st.columns(2)

    with left:
        st.subheader("Customer Churn Distribution")

        churn_data = df["Churn"].value_counts().reset_index()
        churn_data.columns = ["Churn", "Customers"]

        fig = px.pie(
            churn_data,
            names="Churn",
            values="Customers",
            hole=0.5,
            title="Churn vs Retained Customers"
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Churn by Contract")

        contract_data = (
            df.groupby(["Contract", "Churn"])
            .size()
            .reset_index(name="Customers")
        )

        fig = px.bar(
            contract_data,
            x="Contract",
            y="Customers",
            color="Churn",
            barmode="group",
            title="Contract-wise Customer Churn"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    st.subheader("Business Summary")

    st.write(
        f"""
        - The dataset contains **{total_customers:,} customers**.
        - **{churned:,} customers** have discontinued the service.
        - The overall churn rate is **{churn_rate:.2f}%**.
        - Average monthly charges are **${avg_monthly:.2f}**.
        """
    )

# -------------------------------
# CHURN ANALYSIS
# -------------------------------

elif page == "Churn Analysis":

    st.title("📈 Customer Churn Analysis")

    left, right = st.columns(2)

    with left:
        st.subheader("Churn by Internet Service")

        internet_data = (
            df.groupby(["InternetService", "Churn"])
            .size()
            .reset_index(name="Customers")
        )

        fig = px.bar(
            internet_data,
            x="InternetService",
            y="Customers",
            color="Churn",
            barmode="group"
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Churn by Payment Method")

        payment_data = (
            df.groupby(["PaymentMethod", "Churn"])
            .size()
            .reset_index(name="Customers")
        )

        fig = px.bar(
            payment_data,
            x="PaymentMethod",
            y="Customers",
            color="Churn",
            barmode="group"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Monthly Charges vs Tenure")

    fig = px.scatter(
        df,
        x="tenure",
        y="MonthlyCharges",
        color="Churn",
        opacity=0.6,
        title="Customer Tenure and Monthly Charges"
    )

    st.plotly_chart(fig, use_container_width=True)

# -------------------------------
# CUSTOMER EXPLORER
# -------------------------------

elif page == "Customer Explorer":

    st.title("👥 Customer Explorer")

    churn_filter = st.selectbox(
        "Filter by Churn Status",
        ["All", "Yes", "No"]
    )

    contract_filter = st.selectbox(
        "Filter by Contract",
        ["All"] + sorted(df["Contract"].unique().tolist())
    )

    filtered_df = df.copy()

    if churn_filter != "All":
        filtered_df = filtered_df[
            filtered_df["Churn"] == churn_filter
        ]

    if contract_filter != "All":
        filtered_df = filtered_df[
            filtered_df["Contract"] == contract_filter
        ]

    st.metric("Matching Customers", len(filtered_df))

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )

    csv = filtered_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Customer Data",
        data=csv,
        file_name="filtered_customers.csv",
        mime="text/csv"
    )

# -------------------------------
# ML MODEL PERFORMANCE
# -------------------------------

elif page == "ML Model Performance":

    st.title("🤖 Machine Learning Model Performance")

    results = pd.read_csv("reports/model_comparison.csv")

    st.dataframe(
        results.style.format({
            "Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1 Score": "{:.2%}",
            "ROC AUC": "{:.2%}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Model Accuracy Comparison")

    fig = px.bar(
        results,
        x="Model",
        y="Accuracy",
        color="Model",
        title="Accuracy Comparison"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("F1 Score Comparison")

    fig = px.bar(
        results,
        x="Model",
        y="F1 Score",
        color="Model",
        title="F1 Score Comparison"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.success(
        "Selected Model: Logistic Regression"
    )

# -------------------------------
# PREDICT CUSTOMER CHURN
# -------------------------------

elif page == "Predict Customer Churn":

    st.title("🔮 Customer Churn Prediction")

    st.write(
        "Enter customer details to estimate the likelihood "
        "of customer churn."
    )

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            gender = st.selectbox(
                "Gender", ["Female", "Male"]
            )

            senior = st.selectbox(
                "Senior Citizen", [0, 1]
            )

            partner = st.selectbox(
                "Partner", ["Yes", "No"]
            )

            dependents = st.selectbox(
                "Dependents", ["Yes", "No"]
            )

            tenure = st.slider(
                "Tenure (Months)", 0, 72, 12
            )

            phone = st.selectbox(
                "Phone Service", ["Yes", "No"]
            )

            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["Yes", "No", "No phone service"]
            )

            internet = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

            security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )

            backup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )

        with col2:
            device = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )

            support = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"]
            )

            tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"]
            )

            movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"]
            )

            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"]
            )

            paperless = st.selectbox(
                "Paperless Billing", ["Yes", "No"]
            )

            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

            monthly = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                max_value=200.0,
                value=70.0
            )

            total = st.number_input(
                "Total Charges",
                min_value=0.0,
                value=float(monthly * tenure)
            )

        submitted = st.form_submit_button(
            "Predict Customer Churn"
        )

    if submitted:

        input_data = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple_lines,
            "InternetService": internet,
            "OnlineSecurity": security,
            "OnlineBackup": backup,
            "DeviceProtection": device,
            "TechSupport": support,
            "StreamingTV": tv,
            "StreamingMovies": movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total
        }])

        probability = model.predict_proba(
            input_data
        )[0][1]

        prediction = model.predict(input_data)[0]

        st.markdown("---")

        st.subheader("Prediction Result")

        st.metric(
            "Estimated Churn Probability",
            f"{probability * 100:.2f}%"
        )

        if prediction == 1:
            st.error(
                "High Risk: The model predicts that this customer may churn."
            )
        else:
            st.success(
                "Lower Risk: The model predicts that this customer may stay."
            )

        st.progress(float(probability))

        st.caption(
            "This is a model-based estimate, not a guarantee "
            "of future customer behavior."
        )

# -------------------------------
# FOOTER
# -------------------------------

st.sidebar.markdown("---")
st.sidebar.caption("Customer Churn Analytics | 2026")
