import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


def build_preprocessor(numerical_columns: list[str], categorical_columns: list[str]) -> ColumnTransformer:
    """Create a fresh preprocessing ColumnTransformer for numerical and categorical features."""
    numerical_pipeline = Pipeline([
        ("fill_missing", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("fill_missing", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_columns),
        ("categorical", categorical_pipeline, categorical_columns),
    ])


def compute_threshold_curve(y_true: pd.Series, probabilities: np.ndarray) -> list[dict]:
    """Compute held-out evaluation metrics across decision thresholds for the active model."""
    rows = []
    for threshold in np.round(np.arange(0.15, 0.86, 0.05), 2):
        preds = (probabilities >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
        rows.append({
            "Threshold": float(threshold),
            "Accuracy": round(float(accuracy_score(y_true, preds)), 4),
            "Precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
            "Recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
            "F1 Score": round(float(f1_score(y_true, preds, zero_division=0)), 4),
            "TP": int(tp),
            "FP": int(fp),
            "TN": int(tn),
            "FN": int(fn),
        })
    return rows


def main() -> None:
    data_path = Path("data/cleaned_telco_churn.csv")
    if not data_path.exists():
        raise FileNotFoundError("Cleaned dataset not found. Run clean_data.py first.")

    df = pd.read_csv(data_path)

    X = df.drop("Churn", axis=1)
    y = df["Churn"].map({"No": 0, "Yes": 1})
    if y.isnull().any():
        raise ValueError("The Churn column must contain only 'Yes' and 'No'.")

    numerical_columns = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = X.select_dtypes(include=["object", "category", "bool", "str"]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Training rows: {len(X_train)} | Testing rows: {len(X_test)}")

    base_preprocessor = build_preprocessor(numerical_columns, categorical_columns)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=42, class_weight="balanced"
        ),
    }

    results = []
    trained_models = {}
    test_probabilities = {}

    for model_name, model in models.items():
        pipeline = Pipeline([
            ("preprocessing", clone(base_preprocessor)),
            ("model", model),
        ])
        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(y_test, predictions, zero_division=0)
        recall = recall_score(y_test, predictions, zero_division=0)
        f1 = f1_score(y_test, predictions, zero_division=0)
        roc_auc = roc_auc_score(y_test, probabilities)

        results.append({
            "Model": model_name,
            "Accuracy": round(float(accuracy), 4),
            "Precision": round(float(precision), 4),
            "Recall": round(float(recall), 4),
            "F1 Score": round(float(f1), 4),
            "ROC-AUC": round(float(roc_auc), 4),
        })
        trained_models[model_name] = pipeline
        test_probabilities[model_name] = probabilities

        print("\n" + "=" * 48)
        print(f"MODEL: {model_name}")
        print("=" * 48)
        print(
            f"Accuracy: {accuracy:.3f} | Precision: {precision:.3f} | "
            f"Recall: {recall:.3f} | F1: {f1:.3f} | ROC-AUC: {roc_auc:.3f}"
        )
        print("Confusion Matrix:\n", confusion_matrix(y_test, predictions))
        print(
            "Classification Report:\n",
            classification_report(y_test, predictions, target_names=["No Churn", "Churn"], zero_division=0),
        )

    # Rank models by ROC-AUC (Logistic Regression leads in ROC-AUC, Accuracy, and Precision)
    results_df = pd.DataFrame(results).sort_values(by="ROC-AUC", ascending=False).reset_index(drop=True)
    print("\nMODEL COMPARISON")
    print(results_df.to_string(index=False))

    active_model_name = "Logistic Regression"
    active_model = trained_models[active_model_name]

    model_folder = Path("models")
    model_folder.mkdir(parents=True, exist_ok=True)

    model_file = model_folder / "best_churn_model.joblib"
    joblib.dump(active_model, model_file)

    results_file = model_folder / "model_results.json"
    results_file.write_text(results_df.to_json(orient="records", indent=4), encoding="utf-8")

    threshold_file = model_folder / "threshold_metrics.json"
    threshold_rows = compute_threshold_curve(y_test, test_probabilities[active_model_name])
    threshold_file.write_text(json.dumps(threshold_rows, indent=4), encoding="utf-8")

    print(f"\nActive model set to: {active_model_name}")
    print(f"Saved model to: {model_file}")
    print(f"Saved results to: {results_file}")
    print(f"Saved threshold metrics to: {threshold_file}")


if __name__ == "__main__":
    main()
