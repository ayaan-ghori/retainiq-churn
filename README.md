<div align="center">
  <img src="assets/logo.png" alt="RetainIQ Logo" width="84" />
  <h1>RetainIQ — Customer Churn Intelligence</h1>
  <p>
    An interactive customer churn prediction & retention analytics web app powered by
    <strong>scikit-learn</strong>, <strong>Plotly</strong>, and <strong>Streamlit</strong>.
  </p>
  <p>
    <a href="https://share.streamlit.io/"><strong>🚀 Live Demo (add your Streamlit URL)</strong></a>
    ·
    <a href="#-how-the-website-works"><strong>How It Works</strong></a>
    ·
    <a href="#-model-performance"><strong>Model Performance</strong></a>
    ·
    <a href="#-run-locally"><strong>Run Locally</strong></a>
  </p>
</div>

---

## ✨ What RetainIQ Does

RetainIQ turns historical customer and billing data (**7,032** cleaned Telco records) into an actionable workspace for retention teams:

* 📊 **Live Churn Analytics:** Filter customers by contract type, internet service, and tenure to monitor churn rate, monthly revenue at risk (MRR), and segment breakdowns.
* 🎯 **Single & Batch Risk Scoring:** Score individual accounts in real time or upload a CSV to score hundreds of customers at once and export prioritized outreach lists.
* 🔍 **Transparent ML Explanations:** Uses **Logistic Regression** to show *why* a customer received their score via per-customer log-odds feature contributions.
* 🧪 **What-If Retention Simulator:** Test how contract upgrades, autopay incentives, security/support bundles, or monthly discounts lower a customer's churn probability before making an offer.

---

## 🧭 How the Website Works

The app is organized into **5 interactive pages** in the sidebar:

| Page | Purpose | Key Features |
| :--- | :--- | :--- |
| **1. Overview** | Executive retention dashboard | Live global filters (`Contract`, `InternetService`, `tenure`), 4 KPI cards, segment churn-rate chart, account split donut, and tenure histogram. |
| **2. Predict churn** | Individual & bulk risk scoring | **Single customer:** 1-click presets (`High risk`, `Medium risk`, `Loyal`), probability gauge, risk tier badge, retention playbook, log-odds driver chart, and **What-If Simulator**.<br>**Batch CSV:** Upload CSV, filter by `High` / `Medium` / `Low Risk`, and download scored results. |
| **3. Explore data** | Interactive dataset explorer | Defaults to `cleaned_telco_churn.csv` (or upload a custom CSV), numeric histograms, categorical churn splits, **2-way churn rate heatmap**, and data quality CSV export. |
| **4. Model laboratory** | Classifier benchmarks & tuning | Compares all 3 models, includes an interactive **Decision Threshold Simulator** (`0.15–0.85`) with live confusion matrix, and plots signed Logistic Regression weights. |
| **5. Info & Guide** | Documentation & transparency | Explains the ML pipeline, risk tier SLAs, searchable **19-feature dictionary**, and model limitations. |

---

## 🚦 Risk Tiers & Retention Playbooks

| Risk Tier | Churn Probability | Recommended Action |
| :--- | :--- | :--- |
| 🟢 **Low Risk** | `< 30%` | Healthy account — maintain standard lifecycle engagement and referral offers. |
| 🟡 **Medium Risk** | `30% – 59.9%` | Early warning signals — send targeted incentives (e.g., autopay credit or support add-on). |
| 🔴 **High Risk** | `≥ 60%` | Immediate outreach — prioritize 1-year/2-year contract conversion or plan right-sizing. |

---

## 📈 Model Performance

Three classifiers are trained and evaluated on a **stratified 80/20 split** (`5,625` train / `1,407` test rows) using `SimpleImputer`, `StandardScaler`, and `OneHotEncoder` inside a leak-free `sklearn.pipeline.Pipeline`:

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **80.4%** | **64.8%** | 57.2% | 0.608 | **0.836** | ✅ **Active** |
| Decision Tree (`max_depth=5`) | 79.0% | 60.2% | 61.5% | **0.609** | 0.830 | Benchmarked |
| Random Forest (`balanced`) | 76.3% | 54.7% | **64.2%** | 0.590 | 0.814 | Benchmarked |

**Why Logistic Regression is active:** It leads in **ROC-AUC (`0.836`)**, **Accuracy (`80.4%`)**, and **Precision (`64.8%`)**, outputs well-calibrated probabilities, and provides exact per-customer feature attribution.

---

## 📁 Project Structure

```text
retainiq-churn/
├── app.py                     # 5-page Streamlit web application
├── clean_data.py              # Data cleaning script (7,043 raw -> 7,032 cleaned rows)
├── train_model.py             # Trains models, exports Logistic Regression & JSON metrics
├── requirements.txt           # Python dependencies
├── .streamlit/config.toml     # Light executive theme configuration
├── assets/
│   ├── logo.png               # RetainIQ app icon & sidebar logo
│   └── logo.svg               # Vector mark
├── data/
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv
│   └── cleaned_telco_churn.csv
├── models/
│   ├── best_churn_model.joblib
│   ├── model_results.json
│   └── threshold_metrics.json
└── scripts/                   # Archived exploratory scripts (EDA, inspection, importance)
```

---

## 💻 Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/YOUR-USERNAME/retainiq-churn.git
cd retainiq-churn

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies & launch
pip install -r requirements.txt
streamlit run app.py
```

### Retrain the Model (Optional)

```bash
python clean_data.py
python train_model.py
```

---

## ☁️ Deploy on Streamlit Community Cloud

1. Push this repository to GitHub as a **Public** repository.
2. Sign in at [share.streamlit.io](https://share.streamlit.io/) with GitHub.
3. Click **Create app** → select this repository, branch `main`, and main file `app.py` → **Deploy**.
4. *(Tip)* Replace the `Live Demo` link at the top of this README with your deployed `https://....streamlit.app` URL and add screenshots of the app!
