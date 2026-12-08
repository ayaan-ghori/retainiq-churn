
import pandas as pd

# Load the original dataset
df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("Original dataset shape:", df.shape)

# Remove extra spaces from column names and text values
df.columns = df.columns.str.strip()

for column in df.select_dtypes(include="object").columns:
    df[column] = df[column].str.strip()

# Convert TotalCharges from text to numbers
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Check missing values
print("Missing values before cleaning:")
print(df.isnull().sum().sum())

# Check duplicate rows
print("Duplicate rows:", df.duplicated().sum())

# Remove duplicate rows
df = df.drop_duplicates()

# Remove rows with missing values
df = df.dropna()

# Remove customerID because it is only an identifier
df = df.drop("customerID", axis=1)

# Save the cleaned dataset
df.to_csv("data/cleaned_telco_churn.csv", index=False)

print("Cleaned dataset shape:", df.shape)
print("Missing values after cleaning:", df.isnull().sum().sum())
print("Data cleaning completed!")
