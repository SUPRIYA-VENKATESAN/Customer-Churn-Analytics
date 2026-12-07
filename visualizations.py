
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

# Load cleaned data
df = pd.read_csv("data/cleaned_customer_churn.csv")

# Create reports folder
os.makedirs("reports", exist_ok=True)

# Calculate churn percentages
def churn_percentage(column):
    result = pd.crosstab(
        df[column],
        df["Churn"],
        normalize="index"
    ) * 100

    if "Yes" not in result.columns:
        return pd.Series(dtype=float)

    return result["Yes"].sort_values(ascending=False)


# Create 2x2 dashboard
fig = make_subplots(
    rows=2,
    cols=2,
    subplot_titles=(
        "Churn by Contract Type",
        "Churn by Payment Method",
        "Customer Tenure Distribution",
        "Monthly Charges by Churn Status"
    ),
    vertical_spacing=0.15,
    horizontal_spacing=0.12
)

# Chart 1: Contract churn
contract = churn_percentage("Contract")

fig.add_trace(
    go.Bar(
        x=contract.index,
        y=contract.values,
        name="Contract Churn",
        text=contract.round(1),
        texttemplate="%{text}%",
        textposition="outside"
    ),
    row=1, col=1
)

# Chart 2: Payment method churn
payment = churn_percentage("PaymentMethod")

fig.add_trace(
    go.Bar(
        x=payment.index,
        y=payment.values,
        name="Payment Churn",
        text=payment.round(1),
        texttemplate="%{text}%",
        textposition="outside"
    ),
    row=1, col=2
)

# Chart 3: Tenure distribution
for status in ["No", "Yes"]:
    subset = df[df["Churn"] == status]

    fig.add_trace(
        go.Histogram(
            x=subset["tenure"],
            name=f"Churn: {status}",
            opacity=0.65
        ),
        row=2, col=1
    )

# Chart 4: Monthly charges
for status in ["No", "Yes"]:
    subset = df[df["Churn"] == status]

    fig.add_trace(
        go.Box(
            y=subset["MonthlyCharges"],
            name=f"Churn: {status}",
            boxmean=True
        ),
        row=2, col=2
    )

# Dashboard styling
fig.update_layout(
    title="Customer Churn – Exploratory Data Analysis",
    height=850,
    template="plotly_white",
    barmode="group",
    showlegend=True
)

fig.update_yaxes(title_text="Churn Rate (%)", row=1, col=1)
fig.update_yaxes(title_text="Churn Rate (%)", row=1, col=2)
fig.update_xaxes(title_text="Tenure (Months)", row=2, col=1)
fig.update_yaxes(title_text="Customer Count", row=2, col=1)
fig.update_yaxes(title_text="Monthly Charges", row=2, col=2)

# Save interactive dashboard
fig.write_html(
    "reports/churn_visualizations.html"
)

print("Visualizations created successfully!")
print("Saved at: reports/churn_visualizations.html")
