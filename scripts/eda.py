
import pandas as pd
import matplotlib.pyplot as plt

# Load cleaned dataset
df = pd.read_csv("data/cleaned_telco_churn.csv")

# 1. Understand the dataset
print("\n--- Dataset Shape ---")
print(df.shape)

print("\n--- First 5 Rows ---")
print(df.head())

print("\n--- Data Types ---")
print(df.dtypes)

# 2. Descriptive statistics
print("\n--- Numerical Summary ---")
print(df.describe())

print("\n--- Mean ---")
print(df.select_dtypes(include="number").mean())

print("\n--- Median ---")
print(df.select_dtypes(include="number").median())

print("\n--- Mode ---")
print(df.mode().iloc[0])

# 3. Check data quality
print("\n--- Missing Values ---")
print(df.isnull().sum())

print("\n--- Duplicate Rows ---")
print(df.duplicated().sum())

# 4. Frequency distribution of churn
print("\n--- Churn Frequency ---")
print(df["Churn"].value_counts())

print("\n--- Churn Percentage ---")
print(df["Churn"].value_counts(normalize=True) * 100)

# 5. Bar chart: Churn distribution
df["Churn"].value_counts().plot(
    kind="bar",
    color=["steelblue", "salmon"],
    title="Customer Churn Distribution"
)
plt.xlabel("Churn")
plt.ylabel("Number of Customers")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# 6. Histogram: Customer tenure
plt.hist(df["tenure"], bins=20, edgecolor="black")
plt.title("Distribution of Customer Tenure")
plt.xlabel("Tenure (Months)")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.show()

# 7. Grouped bar chart: Contract type vs churn
contract_churn = pd.crosstab(df["Contract"], df["Churn"])

contract_churn.plot(
    kind="bar",
    figsize=(8, 5),
    title="Customer Churn by Contract Type"
)
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

print("\n--- Contract Type vs Churn ---")
print(contract_churn)

# 8. Box plot: Monthly charges by churn
monthly_charges = [
    df.loc[df["Churn"] == "No", "MonthlyCharges"],
    df.loc[df["Churn"] == "Yes", "MonthlyCharges"]
]

plt.boxplot(monthly_charges, tick_labels=["No Churn", "Churn"])
plt.title("Monthly Charges by Churn Status")
plt.xlabel("Churn")
plt.ylabel("Monthly Charges")
plt.tight_layout()
plt.show()

# 9. Box plot: Tenure by churn
tenure_data = [
    df.loc[df["Churn"] == "No", "tenure"],
    df.loc[df["Churn"] == "Yes", "tenure"]
]

plt.boxplot(tenure_data, tick_labels=["No Churn", "Churn"])
plt.title("Tenure by Churn Status")
plt.xlabel("Churn")
plt.ylabel("Tenure (Months)")
plt.tight_layout()
plt.show()

# 10. Box plot: Total charges and potential outliers
plt.boxplot(df["TotalCharges"].dropna())
plt.title("Outlier Analysis of Total Charges")
plt.ylabel("Total Charges")
plt.tight_layout()
plt.show()

# 11. Correlation matrix and heatmap
numeric_df = df.select_dtypes(include="number")
correlation = numeric_df.corr()

print("\n--- Correlation Matrix ---")
print(correlation.round(2))

plt.figure(figsize=(9, 7))
plt.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)

plt.colorbar(label="Correlation")
plt.xticks(
    range(len(correlation.columns)),
    correlation.columns,
    rotation=90
)
plt.yticks(
    range(len(correlation.columns)),
    correlation.columns
)

# Display correlation values in each cell
for i in range(len(correlation.columns)):
    for j in range(len(correlation.columns)):
        plt.text(
            j, i,
            f"{correlation.iloc[i, j]:.2f}",
            ha="center",
            va="center",
            fontsize=8
        )

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

print("\nEDA completed!")
