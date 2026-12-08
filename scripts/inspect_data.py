
import pandas as pd
from pathlib import Path

file_path = Path("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

if not file_path.exists():
    print("Dataset not found. Check the CSV filename and data folder.")
else:
    df = pd.read_csv(file_path)

    print("\n--- Dataset shape ---")
    print(df.shape)

    print("\n--- First 5 rows ---")
    print(df.head())

    print("\n--- Column names ---")
    print(df.columns.tolist())

    print("\n--- Data types ---")
    print(df.dtypes)

    print("\n--- Missing values ---")
    print(df.isnull().sum())

    if "Churn" in df.columns:
        print("\n--- Churn distribution ---")
        print(df["Churn"].value_counts(dropna=False))
