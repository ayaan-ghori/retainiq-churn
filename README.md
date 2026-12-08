# RetainIQ — Customer Churn Intelligence

RetainIQ is a customer retention analytics and churn scoring web app built with **Python**, **scikit-learn**, **Plotly**, and **Streamlit**.

## Active Model

- **Classifier:** Logistic Regression (`models/best_churn_model.joblib`)
- **Held-out Test Performance:** `ROC-AUC 0.836` · `Accuracy 80.4%` · `Precision 64.8%` · `Recall 57.2%` · `F1 0.608`

## Project Structure

```text
retainiq-churn/
├── app.py                   # 5-page Streamlit web application
├── clean_data.py            # Data cleaning pipeline (raw CSV -> cleaned CSV)
├── train_model.py           # Trains classifiers, saves Logistic Regression & metrics
├── requirements.txt         # Pinned Python dependencies
├── .streamlit/config.toml   # Light theme configuration
├── assets/
│   └── logo.png             # RetainIQ brand mark
├── data/
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv
│   └── cleaned_telco_churn.csv
├── models/
│   ├── best_churn_model.joblib
│   ├── model_results.json
│   └── threshold_metrics.json
└── scripts/                 # Archived exploratory scripts
```

## Quick Start

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Retraining

```bash
python clean_data.py
python train_model.py
```
