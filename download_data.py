
import os
import urllib.request
import pandas as pd

os.makedirs("data", exist_ok=True)

url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"

output = "data/customer_churn.csv"

try:
    print("Downloading dataset...")

    urllib.request.urlretrieve(url, output)

    df = pd.read_csv(output)

    print("\nDownload successful!")
    print("Dataset shape:", df.shape)
    print("\nFirst five rows:")
    print(df.head())

except Exception as e:
    print("Download failed:", e)

