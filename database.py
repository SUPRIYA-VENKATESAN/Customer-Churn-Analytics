
import sqlite3
import pandas as pd
import os

# Create database connection
os.makedirs("data", exist_ok=True)
os.makedirs("reports", exist_ok=True)

connection = sqlite3.connect("data/customer_churn.db")

print("=" * 50)
print("CUSTOMER CHURN SQL DATABASE")
print("=" * 50)

# Load cleaned dataset
df = pd.read_csv("data/cleaned_customer_churn.csv")

# Create two related tables
customer_columns = [
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "Contract",
    "Churn"
]

service_columns = [
    "customerID",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges"
]

customers = df[customer_columns]
services = df[service_columns]

# Store data in SQLite tables
customers.to_sql(
    "customers",
    connection,
    if_exists="replace",
    index=False
)

services.to_sql(
    "customer_services",
    connection,
    if_exists="replace",
    index=False
)

print("\nDatabase created successfully!")

# QUERY 1: Total customers
query1 = """
SELECT COUNT(*) AS total_customers
FROM customers;
"""

print("\n1. TOTAL CUSTOMERS")
print(pd.read_sql_query(query1, connection))

# QUERY 2: Churn distribution
query2 = """
SELECT Churn, COUNT(*) AS customer_count
FROM customers
GROUP BY Churn;
"""

print("\n2. CHURN DISTRIBUTION")
print(pd.read_sql_query(query2, connection))

# QUERY 3: Churn by contract
query3 = """
SELECT Contract,
       COUNT(*) AS total_customers,
       SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
       AS churned_customers
FROM customers
GROUP BY Contract
ORDER BY churned_customers DESC;
"""

print("\n3. CHURN BY CONTRACT")
print(pd.read_sql_query(query3, connection))

# QUERY 4: Average monthly charges
query4 = """
SELECT Churn,
       ROUND(AVG(MonthlyCharges), 2) AS average_monthly_charges
FROM customers c
JOIN customer_services s
ON c.customerID = s.customerID
GROUP BY Churn;
"""

print("\n4. AVERAGE MONTHLY CHARGES")
print(pd.read_sql_query(query4, connection))

# QUERY 5: High-value customer records
query5 = """
SELECT c.customerID,
       c.Contract,
       c.Churn,
       s.MonthlyCharges
FROM customers c
JOIN customer_services s
ON c.customerID = s.customerID
WHERE s.MonthlyCharges > 80
ORDER BY s.MonthlyCharges DESC
LIMIT 10;
"""

print("\n5. TOP 10 CUSTOMERS BY MONTHLY CHARGES")
print(pd.read_sql_query(query5, connection))

# Save contract analysis
contract_results = pd.read_sql_query(query3, connection)

contract_results.to_csv(
    "reports/sql_churn_summary.csv",
    index=False
)

# Show database tables
print("\n6. DATABASE TABLES")

tables = pd.read_sql_query(
    "SELECT name FROM sqlite_master WHERE type='table';",
    connection
)

print(tables)

connection.close()

print("\nSQL DATABASE INTEGRATION COMPLETED!")
