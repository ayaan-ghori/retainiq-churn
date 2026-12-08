
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# 1. Load the cleaned dataset
df = pd.read_csv("data/cleaned_telco_churn.csv")

# 2. Separate input features and target
X = df.drop("Churn", axis=1)

# 3. Load the saved model
model = joblib.load("models/best_churn_model.joblib")

# 4. Get the preprocessing steps
preprocessor = model.named_steps["preprocessing"]

# 5. Get the trained Decision Tree
decision_tree = model.named_steps["model"]

# 6. Get the feature names after encoding
feature_names = preprocessor.get_feature_names_out()

# 7. Get the importance of each feature
importance = decision_tree.feature_importances_

# 8. Create a table of feature importance
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

# 9. Sort features from most to least important
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 15 Features Associated with Churn:")
print(importance_df.head(15).to_string(index=False))

# 10. Plot the top 15 features
top_features = importance_df.head(15).sort_values(
    by="Importance",
    ascending=True
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.title("Top 15 Features in the Decision Tree")
plt.xlabel("Feature Importance")
plt.ylabel("Customer Features")
plt.tight_layout()
plt.show()
