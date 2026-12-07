
import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("data/customer_churn.csv")

print("=" * 50)
print("CUSTOMER CHURN DATA ANALYSIS")
print("=" * 50)

# 1. Dataset information
print("\n1. DATASET SHAPE")
print(df.shape)

print("\n2. COLUMN NAMES")
print(df.columns.tolist())

# 2. Missing values
print("\n3. MISSING VALUES")
print(df.isnull().sum())

# 3. Remove duplicate records
print("\n4. DUPLICATES")
print("Duplicate rows:", df.duplicated().sum())

df.drop_duplicates(inplace=True)

# 4. Clean TotalCharges
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

df["TotalCharges"] = df["TotalCharges"].fillna(
    df["TotalCharges"].median()
)

# 5. Check data types
print("\n5. DATA TYPES")
print(df.dtypes)

# 6. Customer churn analysis
print("\n6. CHURN DISTRIBUTION")
print(df["Churn"].value_counts())

churn_rate = (df["Churn"] == "Yes").mean() * 100

print(f"\nChurn Rate: {churn_rate:.2f}%")

# 7. Revenue analysis
print("\n7. REVENUE ANALYSIS")
print("Average Monthly Charges:",
      round(df["MonthlyCharges"].mean(), 2))

print("Average Total Charges:",
      round(df["TotalCharges"].mean(), 2))

# 8. Contract analysis
print("\n8. CONTRACT ANALYSIS")
print(pd.crosstab(df["Contract"], df["Churn"]))

# 9. Save cleaned dataset
df.to_csv("data/cleaned_customer_churn.csv", index=False)

print("\nCleaned dataset saved successfully!")
print("FINAL SHAPE:", df.shape)
