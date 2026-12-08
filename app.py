import base64
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

LOGO_PNG_PATH = Path("assets/logo.png")

st.set_page_config(
    page_title="RetainIQ — Customer Churn Intelligence",
    page_icon=str(LOGO_PNG_PATH) if LOGO_PNG_PATH.exists() else None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Paths & Cached Loaders ─────────────────────────────────────
MODEL_PATH = Path("models/best_churn_model.joblib")
RESULTS_PATH = Path("models/model_results.json")
THRESHOLD_PATH = Path("models/threshold_metrics.json")
DATA_PATH = Path("data/cleaned_telco_churn.csv")


@st.cache_resource
def load_model():
    if MODEL_PATH.exists():
        try:
            return joblib.load(MODEL_PATH)
        except Exception:
            pass
    # Auto-train on first boot if the serialized model is missing or incompatible
    try:
        import train_model

        train_model.main()
        if MODEL_PATH.exists():
            return joblib.load(MODEL_PATH)
    except Exception:
        return None
    return None


@st.cache_data
def load_json_df(path_str: str) -> pd.DataFrame:
    p = Path(path_str)
    if p.exists():
        return pd.DataFrame(json.loads(p.read_text(encoding="utf-8")))
    return pd.DataFrame()


@st.cache_data
def load_default_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH) if DATA_PATH.exists() else pd.DataFrame()


def get_logo_data_uri() -> str | None:
    if LOGO_PNG_PATH.exists():
        b64 = base64.b64encode(LOGO_PNG_PATH.read_bytes()).decode("ascii")
        return f"data:image/png;base64,{b64}"
    return None


churn_model = load_model()
results_df = load_json_df(str(RESULTS_PATH))
threshold_df = load_json_df(str(THRESHOLD_PATH))
default_df = load_default_data()

# ── Palette & Styles ───────────────────────────────────────────
BG = "#F8FAFC"
SURFACE = "#FFFFFF"
NAVY = "#0F172A"
MUTED = "#64748B"
BORDER = "#E2E8F0"
BLUE = "#2563EB"
CORAL = "#EA580C"
GREEN = "#059669"
AMBER = "#D97706"
RED = "#DC2626"

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

html, body, [class*="css"] {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
  -webkit-font-smoothing: antialiased;
}

.stApp {
  background-color: #F8FAFC;
  color: #0F172A;
}

[data-testid="stHeader"] {
  background: rgba(248, 250, 252, 0.85);
  backdrop-filter: blur(10px);
}

[data-testid="stSidebar"] {
  background-color: #FFFFFF;
  border-right: 1px solid #E2E8F0;
}

[data-testid="stSidebar"] > div:first-child {
  padding-top: 1.25rem;
}

/* Brand Header */
.brand-wrap {
  display: flex;
  align-items: center;
  gap: 11px;
  padding: 2px 0 6px;
}
.brand-logo {
  width: 36px;
  height: 36px;
  border-radius: 9px;
  object-fit: cover;
}
.brand-title {
  font: 700 19px 'Plus Jakarta Sans', sans-serif;
  letter-spacing: -0.4px;
  color: #0F172A;
  line-height: 1.1;
}
.brand-tag {
  font-size: 11px;
  color: #64748B;
  font-weight: 500;
  margin-top: 2px;
}

/* Page Title */
.pg-header {
  margin-bottom: 20px;
}
.pg-title {
  font: 700 clamp(24px, 2.6vw, 30px) 'Plus Jakarta Sans', sans-serif;
  letter-spacing: -0.7px;
  color: #0F172A;
  margin: 0 0 6px 0;
  line-height: 1.2;
}
.pg-sub {
  color: #64748B;
  font-size: 14px;
  line-height: 1.55;
  margin: 0;
  max-width: 720px;
}

/* KPI Cards */
.kpi-card {
  background: #FFFFFF;
  border: 1px solid #E2E8F0;
  border-radius: 12px;
  padding: 16px 18px;
  transition: border-color 0.15s ease, box-shadow 0.15s ease;
}
.kpi-card:hover {
  border-color: #CBD5E1;
  box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
}
.kpi-label {
  font-size: 12.5px;
  font-weight: 500;
  color: #64748B;
  margin-bottom: 8px;
}
.kpi-value {
  font: 700 26px 'Plus Jakarta Sans', sans-serif;
  font-variant-numeric: tabular-nums;
  letter-spacing: -0.6px;
  color: #0F172A;
  line-height: 1.15;
}
.kpi-note {
  font-size: 12px;
  color: #64748B;
  margin-top: 6px;
}

/* Section Headers inside Cards */
.sec-title {
  font: 600 15px 'Plus Jakarta Sans', sans-serif;
  color: #0F172A;
  margin-bottom: 2px;
}
.sec-sub {
  font-size: 12.5px;
  color: #64748B;
  margin-bottom: 12px;
}

/* Status Badges with subtle indicator dot */
.badge {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 10px;
  border-radius: 6px;
  font-size: 12px;
  font-weight: 600;
}
.badge-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  display: inline-block;
}
.badge-low { background: #ECFDF5; color: #065F46; border: 1px solid #A7F3D0; }
.badge-low .badge-dot { background: #059669; }
.badge-medium { background: #FFFBEB; color: #92400E; border: 1px solid #FDE68A; }
.badge-medium .badge-dot { background: #D97706; }
.badge-high { background: #FEF2F2; color: #991B1B; border: 1px solid #FECACA; }
.badge-high .badge-dot { background: #DC2626; }
.badge-blue { background: #EFF6FF; color: #1E40AF; border: 1px solid #BFDBFE; }
.badge-blue .badge-dot { background: #2563EB; }

/* Containers & Forms */
[data-testid="stVerticalBlockBorderWrapper"] {
  background: #FFFFFF;
  border-color: #E2E8F0 !important;
  border-radius: 12px !important;
}

div[data-testid="stForm"] {
  background: #FFFFFF;
  border: 1px solid #E2E8F0;
  border-radius: 12px;
  padding: 20px;
}

/* Clean Light Inputs */
.stApp [data-testid="stWidgetLabel"] p {
  color: #334155 !important;
  font-weight: 500 !important;
  font-size: 13px !important;
}

.stApp [data-baseweb="select"] > div {
  background-color: #FFFFFF !important;
  border: 1px solid #CBD5E1 !important;
  border-radius: 8px !important;
}
.stApp [data-baseweb="select"] > div:hover {
  border-color: #2563EB !important;
}
.stApp [data-baseweb="select"] span,
.stApp [data-baseweb="select"] input,
.stApp [data-baseweb="select"] [data-testid="stMarkdownContainer"] p {
  color: #0F172A !important;
  -webkit-text-fill-color: #0F172A !important;
}
.stApp [data-baseweb="select"] svg {
  color: #475569 !important;
  fill: #475569 !important;
}

div[data-baseweb="popover"] ul,
div[data-baseweb="popover"] [role="listbox"] {
  background-color: #FFFFFF !important;
  border: 1px solid #E2E8F0 !important;
}
div[data-baseweb="popover"] [role="option"] {
  background-color: #FFFFFF !important;
  color: #0F172A !important;
}
div[data-baseweb="popover"] [role="option"]:hover,
div[data-baseweb="popover"] [role="option"][aria-selected="true"] {
  background-color: #EFF6FF !important;
  color: #1D4ED8 !important;
}

.stApp [data-testid="stNumberInput"] input,
.stApp [data-testid="stTextInput"] input {
  background-color: #FFFFFF !important;
  color: #0F172A !important;
  -webkit-text-fill-color: #0F172A !important;
  border: 1px solid #CBD5E1 !important;
  border-radius: 8px !important;
}

/* Buttons */
.stButton > button,
.stFormSubmitButton > button,
.stDownloadButton > button {
  border-radius: 8px;
  min-height: 38px;
  font-weight: 600;
  font-size: 13.5px;
  transition: all 0.15s ease;
}

.stApp .stButton > button[kind="primary"],
.stApp .stFormSubmitButton > button {
  background-color: #2563EB !important;
  color: #FFFFFF !important;
  border: 1px solid #2563EB !important;
}
.stApp .stButton > button[kind="primary"]:hover,
.stApp .stFormSubmitButton > button:hover {
  background-color: #1D4ED8 !important;
  border-color: #1D4ED8 !important;
}

.stApp .stButton > button:not([kind="primary"]),
.stApp .stDownloadButton > button:not([kind="primary"]) {
  background-color: #FFFFFF !important;
  color: #0F172A !important;
  border: 1px solid #CBD5E1 !important;
}
.stApp .stButton > button:not([kind="primary"]):hover,
.stApp .stDownloadButton > button:not([kind="primary"]):hover {
  border-color: #2563EB !important;
  color: #2563EB !important;
  background-color: #F8FAFC !important;
}

/* Tabs */
button[data-baseweb="tab"] {
  font-weight: 600 !important;
  font-size: 13.5px !important;
}

div[data-testid="stMetric"] {
  background: #FFFFFF;
  border: 1px solid #E2E8F0;
  border-radius: 10px;
  padding: 12px 14px;
}

div[data-testid="stDataFrame"] {
  border: 1px solid #E2E8F0;
  border-radius: 10px;
  overflow: hidden;
}

hr {
  border-color: #E2E8F0;
}
</style>
""",
    unsafe_allow_html=True,
)


# ── Helpers ────────────────────────────────────────────────────
def page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="pg-header"><h1 class="pg-title">{title}</h1><p class="pg-sub">{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def section_header(title: str, subtitle: str | None = None) -> None:
    sub_html = f'<div class="sec-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(f'<div class="sec-title">{title}</div>{sub_html}', unsafe_allow_html=True)


def kpi_card(label: str, value: str, note: str) -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
          <div class="kpi-label">{label}</div>
          <div class="kpi-value">{value}</div>
          <div class="kpi-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_badge(label: str, tier: str) -> str:
    cls_map = {"low": "badge-low", "medium": "badge-medium", "high": "badge-high", "blue": "badge-blue"}
    cls = cls_map.get(tier, "badge-blue")
    return f'<span class="badge {cls}"><span class="badge-dot"></span>{label}</span>'


def style_plotly(fig: go.Figure, height: int = 330) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=26, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=NAVY, size=12),
        legend=dict(bgcolor="rgba(0,0,0,0)", borderwidth=0, orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hoverlabel=dict(bgcolor=NAVY, font_color="#FFFFFF", font_family="Inter, sans-serif"),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=BORDER)
    fig.update_yaxes(gridcolor="#F1F5F9", zeroline=False, showline=False)
    return fig


def classify_risk(prob: float) -> tuple[str, str, str]:
    if prob >= 0.60:
        return "High Risk", "high", RED
    if prob >= 0.30:
        return "Medium Risk", "medium", AMBER
    return "Low Risk", "low", GREEN


def build_retention_playbook(profile: dict, prob: float) -> list[str]:
    actions: list[str] = []
    if profile["Contract"] == "Month-to-month":
        actions.append("Offer a **1-year or 2-year contract conversion** with a 10–15% loyalty credit.")
    if profile["tenure"] < 12:
        actions.append("Trigger an **early-tenure onboarding check-in** to resolve setup or billing friction.")
    if profile["InternetService"] == "Fiber optic" and (
        profile["OnlineSecurity"] == "No" or profile["TechSupport"] == "No"
    ):
        actions.append("Bundle **Online Security or Tech Support**—unprotected fiber accounts churn at higher rates.")
    if profile["PaymentMethod"] == "Electronic check":
        actions.append("Encourage switching to **automatic bank transfer or card billing** with a small autopay incentive.")
    if profile["MonthlyCharges"] >= 80:
        actions.append("Review tier pricing for **plan right-sizing** to reduce price sensitivity.")
    if not actions:
        if prob >= 0.30:
            actions.append("Send a **proactive satisfaction check** or targeted loyalty perk prior to next billing cycle.")
        else:
            actions.append("Account is stable. Maintain standard **periodic engagement** and referral outreach.")
    return actions


def clean_feature_label(raw: str) -> str:
    label = raw.replace("numerical__", "").replace("categorical__", "")
    return label.replace("_", ": ", 1).replace("_", " ")


def extract_model_weights(model) -> pd.DataFrame:
    """Return signed coefficients for Logistic Regression or importances for tree models."""
    if model is None:
        return pd.DataFrame()
    try:
        preprocessor = model.named_steps["preprocessing"]
        estimator = model.named_steps["model"]
        names = [clean_feature_label(n) for n in preprocessor.get_feature_names_out()]
        if hasattr(estimator, "coef_"):
            vals = estimator.coef_[0]
            return (
                pd.DataFrame({"Feature": names, "Effect": vals, "Magnitude": np.abs(vals)})
                .sort_values("Magnitude", ascending=False)
                .reset_index(drop=True)
            )
        if hasattr(estimator, "feature_importances_"):
            vals = estimator.feature_importances_
            return (
                pd.DataFrame({"Feature": names, "Effect": vals, "Magnitude": vals})
                .sort_values("Magnitude", ascending=False)
                .reset_index(drop=True)
            )
    except Exception:
        pass
    return pd.DataFrame()


def compute_customer_contributions(model, input_df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-feature log-odds contributions for an individual customer (linear models)."""
    try:
        preprocessor = model.named_steps["preprocessing"]
        estimator = model.named_steps["model"]
        if not hasattr(estimator, "coef_"):
            return pd.DataFrame()
        transformed = preprocessor.transform(input_df)
        if hasattr(transformed, "toarray"):
            vec = transformed.toarray()[0]
        else:
            vec = np.asarray(transformed)[0]
        coefs = estimator.coef_[0]
        names = [clean_feature_label(n) for n in preprocessor.get_feature_names_out()]
        contrib = vec * coefs
        df_c = pd.DataFrame({"Feature": names, "Contribution": contrib, "Abs": np.abs(contrib)})
        # Keep active features only (non-zero contribution)
        df_c = df_c[df_c["Abs"] > 1e-4].sort_values("Abs", ascending=False).reset_index(drop=True)
        return df_c
    except Exception:
        return pd.DataFrame()


def normalize_profile(raw: dict) -> dict:
    p = dict(raw)
    if p["PhoneService"] == "No":
        p["MultipleLines"] = "No phone service"
    if p["InternetService"] == "No":
        for col in [
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
        ]:
            p[col] = "No internet service"
    return p


# ── Presets for Quick Single-Customer Demo ─────────────────────
PRESETS = {
    "high_risk": {
        "p_gender": "Female",
        "p_senior": "No",
        "p_partner": "No",
        "p_dependents": "No",
        "p_tenure": 2,
        "p_phone": "Yes",
        "p_mult": "No",
        "p_net": "Fiber optic",
        "p_sec": "No",
        "p_bak": "No",
        "p_dev": "No",
        "p_sup": "No",
        "p_tv": "Yes",
        "p_mov": "Yes",
        "p_contract": "Month-to-month",
        "p_paper": "Yes",
        "p_pay": "Electronic check",
        "p_monthly": 94.5,
        "p_total": 189.0,
    },
    "mid_risk": {
        "p_gender": "Male",
        "p_senior": "No",
        "p_partner": "Yes",
        "p_dependents": "No",
        "p_tenure": 18,
        "p_phone": "Yes",
        "p_mult": "Yes",
        "p_net": "DSL",
        "p_sec": "Yes",
        "p_bak": "No",
        "p_dev": "No",
        "p_sup": "No",
        "p_tv": "No",
        "p_mov": "No",
        "p_contract": "Month-to-month",
        "p_paper": "Yes",
        "p_pay": "Mailed check",
        "p_monthly": 58.0,
        "p_total": 1044.0,
    },
    "loyal": {
        "p_gender": "Female",
        "p_senior": "No",
        "p_partner": "Yes",
        "p_dependents": "Yes",
        "p_tenure": 64,
        "p_phone": "Yes",
        "p_mult": "Yes",
        "p_net": "DSL",
        "p_sec": "Yes",
        "p_bak": "Yes",
        "p_dev": "Yes",
        "p_sup": "Yes",
        "p_tv": "No",
        "p_mov": "No",
        "p_contract": "Two year",
        "p_paper": "No",
        "p_pay": "Bank transfer (automatic)",
        "p_monthly": 68.5,
        "p_total": 4384.0,
    },
}


def apply_preset(name: str) -> None:
    for k, v in PRESETS[name].items():
        st.session_state[k] = v


# Ensure defaults exist in session_state on initial load
for k, v in PRESETS["mid_risk"].items():
    if k not in st.session_state:
        st.session_state[k] = v


# ── Sidebar ────────────────────────────────────────────────────
if "pending_navigation" in st.session_state:
    st.session_state.navigation = st.session_state.pending_navigation
    del st.session_state.pending_navigation

with st.sidebar:
    logo_uri = get_logo_data_uri()
    if logo_uri:
        st.markdown(
            f"""
            <div class="brand-wrap">
              <img src="{logo_uri}" class="brand-logo" alt="RetainIQ Logo"/>
              <div>
                <div class="brand-title">RetainIQ</div>
                <div class="brand-tag">Retention Analytics</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown("**RetainIQ**")

    st.divider()
    page = st.radio(
        "Navigation",
        ["Overview", "Predict churn", "Explore data", "Model laboratory", "Info & Guide"],
        label_visibility="collapsed",
        key="navigation",
    )

    st.divider()
    st.caption("ACTIVE MODEL")
    if churn_model is not None:
        estimator_name = type(churn_model.named_steps["model"]).__name__
        display_name = "Logistic Regression" if "Logistic" in estimator_name else estimator_name
        st.markdown(status_badge(display_name, "blue"), unsafe_allow_html=True)
        if not results_df.empty:
            match = results_df[results_df["Model"] == display_name]
            if not match.empty:
                r = match.iloc[0]
                st.caption(f"ROC-AUC {r['ROC-AUC']:.3f} · Accuracy {r['Accuracy']:.1%}")
    else:
        st.warning("No model loaded. Run `python train_model.py`.")

    st.divider()
    st.caption("Telco Customer Churn · v2.0")


# ── Page 1: Overview ───────────────────────────────────────────
if page == "Overview":
    page_header(
        "Retention Overview",
        "Monitor customer churn, revenue exposure, and segment trends across the active customer base.",
    )

    if default_df.empty:
        st.error("Dataset `data/cleaned_telco_churn.csv` not found. Run `python clean_data.py` first.")
    else:
        with st.container(border=True):
            f1, f2, f3 = st.columns([1.2, 1.2, 1.6], gap="medium")
            contracts = ["All"] + sorted(default_df["Contract"].unique().tolist())
            internets = ["All"] + sorted(default_df["InternetService"].unique().tolist())
            sel_contract = f1.selectbox("Contract type", contracts, key="ov_contract")
            sel_internet = f2.selectbox("Internet service", internets, key="ov_internet")
            min_t, max_t = int(default_df["tenure"].min()), int(default_df["tenure"].max())
            sel_tenure = f3.slider("Tenure range (months)", min_t, max_t, (min_t, max_t), key="ov_tenure")

        filtered = default_df[
            (default_df["tenure"] >= sel_tenure[0]) & (default_df["tenure"] <= sel_tenure[1])
        ]
        if sel_contract != "All":
            filtered = filtered[filtered["Contract"] == sel_contract]
        if sel_internet != "All":
            filtered = filtered[filtered["InternetService"] == sel_internet]

        if filtered.empty:
            st.info("No customers match the selected filters.")
        else:
            churn_mask = filtered["Churn"] == "Yes"
            total_n = len(filtered)
            churn_n = int(churn_mask.sum())
            churn_rate = churn_mask.mean()
            mrr_risk = filtered.loc[churn_mask, "MonthlyCharges"].sum()
            avg_tenure = filtered["tenure"].mean()

            c1, c2, c3, c4 = st.columns(4, gap="medium")
            with c1:
                kpi_card("Customers in view", f"{total_n:,}", f"{total_n / len(default_df):.1%} of total dataset")
            with c2:
                kpi_card("Churn rate", f"{churn_rate:.1%}", f"{churn_n:,} churned accounts")
            with c3:
                kpi_card("Monthly revenue at risk", f"${mrr_risk:,.0f}", "Sum of MRR for churned users")
            with c4:
                kpi_card("Average tenure", f"{avg_tenure:.1f} mo", f"Retained share: {1 - churn_rate:.1%}")

            st.write("")
            left, right = st.columns([1.55, 1], gap="medium")

            with left:
                with st.container(border=True):
                    section_header("Churn rate by segment", "Compare attrition percentages across key attributes")
                    dim = st.selectbox(
                        "Group by",
                        ["Contract", "InternetService", "PaymentMethod", "TechSupport", "PaperlessBilling"],
                        label_visibility="collapsed",
                        key="ov_dim",
                    )
                    seg = (
                        filtered.groupby(dim, as_index=False)
                        .agg(Customers=("Churn", "count"), ChurnRate=("Churn", lambda s: (s == "Yes").mean() * 100))
                        .sort_values("ChurnRate", ascending=True)
                    )
                    fig_bar = px.bar(
                        seg,
                        x="ChurnRate",
                        y=dim,
                        orientation="h",
                        text=seg["ChurnRate"].map(lambda v: f"{v:.1f}%"),
                        hover_data={"Customers": ":,", "ChurnRate": ":.1f"},
                        color_discrete_sequence=[BLUE],
                    )
                    fig_bar.update_traces(textposition="outside", cliponaxis=False)
                    fig_bar.update_layout(xaxis_title="Churn Rate (%)", yaxis_title="", xaxis_range=[0, max(seg["ChurnRate"].max() * 1.18, 10)])
                    st.plotly_chart(style_plotly(fig_bar, height=310), use_container_width=True)

            with right:
                with st.container(border=True):
                    section_header("Account status split", "Retained vs. Churned in current slice")
                    comp = (
                        filtered["Churn"]
                        .map({"No": "Retained", "Yes": "Churned"})
                        .value_counts()
                        .reset_index()
                    )
                    comp.columns = ["Status", "Count"]
                    fig_donut = px.pie(
                        comp,
                        names="Status",
                        values="Count",
                        hole=0.62,
                        color="Status",
                        color_discrete_map={"Retained": BLUE, "Churned": CORAL},
                    )
                    fig_donut.update_traces(textinfo="percent+label", textposition="inside")
                    fig_donut.update_layout(showlegend=False)
                    st.plotly_chart(style_plotly(fig_donut, height=350), use_container_width=True)

            with st.container(border=True):
                section_header("Tenure distribution", "Churned vs. retained volume across customer lifespan")
                fig_hist = px.histogram(
                    filtered,
                    x="tenure",
                    color="Churn",
                    nbins=24,
                    barmode="overlay",
                    opacity=0.72,
                    color_discrete_map={"No": BLUE, "Yes": CORAL},
                    labels={"tenure": "Tenure (months)", "Churn": "Churned"},
                )
                fig_hist.update_layout(yaxis_title="Customers")
                st.plotly_chart(style_plotly(fig_hist, height=270), use_container_width=True)


# ── Page 2: Predict Churn ──────────────────────────────────────
elif page == "Predict churn":
    page_header(
        "Churn Risk Assessment",
        "Score individual accounts with live Logistic Regression attribution and what-if simulations, or upload a CSV batch.",
    )

    if churn_model is None:
        st.error("Active model not found at `models/best_churn_model.joblib`. Run `python train_model.py` first.")
    else:
        tab_single, tab_batch = st.tabs(["Single customer", "Batch CSV scoring"])

        with tab_single:
            p_cols = st.columns([1, 1, 1, 1.5], gap="small")
            if p_cols[0].button("Preset: High risk", use_container_width=True):
                apply_preset("high_risk")
                st.rerun()
            if p_cols[1].button("Preset: Medium risk", use_container_width=True):
                apply_preset("mid_risk")
                st.rerun()
            if p_cols[2].button("Preset: Loyal", use_container_width=True):
                apply_preset("loyal")
                st.rerun()

            with st.form("customer_profile"):
                a, b, c = st.columns(3, gap="large")
                with a:
                    st.markdown("#### Customer profile")
                    gender = st.selectbox("Gender", ["Female", "Male"], key="p_gender")
                    senior = st.selectbox("Senior citizen", ["No", "Yes"], key="p_senior")
                    partner = st.selectbox("Has partner", ["Yes", "No"], key="p_partner")
                    dependents = st.selectbox("Has dependents", ["No", "Yes"], key="p_dependents")
                    tenure = st.slider("Tenure (months)", 0, 72, key="p_tenure")

                with b:
                    st.markdown("#### Subscribed services")
                    phone = st.selectbox("Phone service", ["Yes", "No"], key="p_phone")
                    multiple_lines = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"], key="p_mult")
                    internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"], key="p_net")
                    online_security = st.selectbox("Online security", ["No", "Yes", "No internet service"], key="p_sec")
                    online_backup = st.selectbox("Online backup", ["No", "Yes", "No internet service"], key="p_bak")
                    device_protection = st.selectbox("Device protection", ["No", "Yes", "No internet service"], key="p_dev")
                    support = st.selectbox("Tech support", ["No", "Yes", "No internet service"], key="p_sup")
                    streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"], key="p_tv")
                    streaming_movies = st.selectbox("Streaming movies", ["No", "Yes", "No internet service"], key="p_mov")

                with c:
                    st.markdown("#### Contract & billing")
                    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"], key="p_contract")
                    paperless = st.selectbox("Paperless billing", ["Yes", "No"], key="p_paper")
                    payment = st.selectbox(
                        "Payment method",
                        [
                            "Electronic check",
                            "Mailed check",
                            "Bank transfer (automatic)",
                            "Credit card (automatic)",
                        ],
                        key="p_pay",
                    )
                    monthly = st.number_input("Monthly charges ($)", min_value=0.0, max_value=1000.0, key="p_monthly")
                    total = st.number_input("Total charges ($)", min_value=0.0, max_value=100000.0, key="p_total")

                submitted = st.form_submit_button("Calculate churn risk", type="primary", use_container_width=True)

            if submitted:
                raw_profile = {
                    "gender": gender,
                    "SeniorCitizen": 1 if senior == "Yes" else 0,
                    "Partner": partner,
                    "Dependents": dependents,
                    "tenure": tenure,
                    "PhoneService": phone,
                    "MultipleLines": multiple_lines,
                    "InternetService": internet,
                    "OnlineSecurity": online_security,
                    "OnlineBackup": online_backup,
                    "DeviceProtection": device_protection,
                    "TechSupport": support,
                    "StreamingTV": streaming_tv,
                    "StreamingMovies": streaming_movies,
                    "Contract": contract,
                    "PaperlessBilling": paperless,
                    "PaymentMethod": payment,
                    "MonthlyCharges": monthly,
                    "TotalCharges": total,
                }
                st.session_state["last_scored_profile"] = normalize_profile(raw_profile)

            if "last_scored_profile" in st.session_state:
                profile = st.session_state["last_scored_profile"]
                expected_columns = churn_model.named_steps["preprocessing"].feature_names_in_
                input_df = pd.DataFrame([profile]).reindex(columns=expected_columns)

                try:
                    churn_prob = float(churn_model.predict_proba(input_df)[0][1])
                    tier_label, tier_key, gauge_color = classify_risk(churn_prob)
                    playbook = build_retention_playbook(profile, churn_prob)

                    st.write("")
                    r_left, r_right = st.columns([1, 1.35], gap="medium")

                    with r_left:
                        with st.container(border=True):
                            st.markdown(status_badge(tier_label, tier_key), unsafe_allow_html=True)
                            fig_gauge = go.Figure(
                                go.Indicator(
                                    mode="gauge+number",
                                    value=churn_prob * 100,
                                    number={"suffix": "%", "valueformat": ".1f"},
                                    title={"text": "Churn Probability", "font": {"size": 13, "color": MUTED}},
                                    gauge={
                                        "axis": {"range": [0, 100], "ticksuffix": "%"},
                                        "bar": {"color": gauge_color},
                                        "bgcolor": "#F1F5F9",
                                        "steps": [
                                            {"range": [0, 30], "color": "#ECFDF5"},
                                            {"range": [30, 60], "color": "#FFFBEB"},
                                            {"range": [60, 100], "color": "#FEF2F2"},
                                        ],
                                    },
                                )
                            )
                            fig_gauge.update_layout(
                                height=235,
                                margin=dict(l=18, r=18, t=36, b=8),
                                paper_bgcolor="rgba(0,0,0,0)",
                                font=dict(family="Inter, sans-serif", color=NAVY),
                            )
                            st.plotly_chart(fig_gauge, use_container_width=True)

                    with r_right:
                        with st.container(border=True):
                            section_header("Recommended retention actions", "Tailored to this customer's contract, tenure, and services")
                            for action in playbook:
                                st.markdown(f"- {action}")
                            st.divider()
                            st.caption("Risk thresholds: Low (< 30%) · Medium (30%–59.9%) · High (≥ 60%).")

                    # Per-customer Logistic Regression driver breakdown + What-If Simulator
                    sim_col, drv_col = st.columns([1.05, 1.25], gap="medium")

                    with sim_col:
                        with st.container(border=True):
                            section_header("What-if retention simulator", "Test how retention offers change this account's predicted risk")
                            sim_contract = st.selectbox(
                                "Simulated contract",
                                ["Month-to-month", "One year", "Two year"],
                                index=["Month-to-month", "One year", "Two year"].index(profile["Contract"]),
                                key="sim_contract",
                            )
                            sim_pay = st.selectbox(
                                "Simulated payment method",
                                [
                                    "Electronic check",
                                    "Mailed check",
                                    "Bank transfer (automatic)",
                                    "Credit card (automatic)",
                                ],
                                index=[
                                    "Electronic check",
                                    "Mailed check",
                                    "Bank transfer (automatic)",
                                    "Credit card (automatic)",
                                ].index(profile["PaymentMethod"]),
                                key="sim_pay",
                            )
                            sim_discount = st.slider("Monthly bill discount (%)", 0, 40, 0, step=5, key="sim_disc")
                            add_support = st.checkbox(
                                "Include Tech Support & Online Security",
                                value=(profile["TechSupport"] == "Yes" and profile["OnlineSecurity"] == "Yes"),
                                disabled=(profile["InternetService"] == "No"),
                                key="sim_sup",
                            )

                            sim_profile = dict(profile)
                            sim_profile["Contract"] = sim_contract
                            sim_profile["PaymentMethod"] = sim_pay
                            sim_profile["MonthlyCharges"] = round(profile["MonthlyCharges"] * (1 - sim_discount / 100.0), 2)
                            if sim_profile["InternetService"] != "No" and add_support:
                                sim_profile["TechSupport"] = "Yes"
                                sim_profile["OnlineSecurity"] = "Yes"

                            sim_df = pd.DataFrame([sim_profile]).reindex(columns=expected_columns)
                            sim_prob = float(churn_model.predict_proba(sim_df)[0][1])
                            delta_pts = (sim_prob - churn_prob) * 100
                            sim_tier, _, _ = classify_risk(sim_prob)

                            st.metric(
                                "Simulated churn probability",
                                f"{sim_prob:.1%}",
                                delta=f"{delta_pts:+.1f} percentage pts ({sim_tier})",
                                delta_color="inverse",
                            )

                    with drv_col:
                        with st.container(border=True):
                            section_header("Why this score?", "Top positive & negative log-odds contributions for this customer")
                            contrib_df = compute_customer_contributions(churn_model, input_df)
                            if contrib_df.empty:
                                st.info("Contribution breakdown is available for linear models.")
                            else:
                                top_c = contrib_df.head(8).sort_values("Contribution", ascending=True)
                                top_c["Direction"] = np.where(top_c["Contribution"] >= 0, "Increases risk", "Reduces risk")
                                fig_c = px.bar(
                                    top_c,
                                    x="Contribution",
                                    y="Feature",
                                    orientation="h",
                                    color="Direction",
                                    color_discrete_map={"Increases risk": CORAL, "Reduces risk": BLUE},
                                )
                                fig_c.update_layout(yaxis_title="", xaxis_title="Log-odds impact")
                                st.plotly_chart(style_plotly(fig_c, height=280), use_container_width=True)

                except Exception as error:
                    st.error(f"Prediction failed: {error}")

        with tab_batch:
            with st.container(border=True):
                section_header("Batch customer scoring", "Upload a CSV of customer records to score and prioritize outreach.")
                batch_file = st.file_uploader("Upload customer CSV", type=["csv"], key="batch_csv")

                if batch_file is not None:
                    try:
                        batch_df = pd.read_csv(batch_file)
                        if batch_df.empty:
                            st.warning("Uploaded CSV has no rows.")
                        else:
                            expected_columns = churn_model.named_steps["preprocessing"].feature_names_in_
                            missing_cols = [col for col in expected_columns if col not in batch_df.columns]
                            if missing_cols:
                                st.error(f"Missing required columns: {', '.join(missing_cols)}")
                            else:
                                scored_input = batch_df[expected_columns].copy()
                                if "TotalCharges" in scored_input.columns:
                                    scored_input["TotalCharges"] = pd.to_numeric(scored_input["TotalCharges"], errors="coerce")

                                probs = churn_model.predict_proba(scored_input)[:, 1]
                                out_df = batch_df.copy()
                                out_df["Churn_Probability"] = np.round(probs, 4)
                                out_df["Risk_Tier"] = [classify_risk(p)[0] for p in probs]

                                m1, m2, m3 = st.columns(3)
                                m1.metric("Customers scored", f"{len(out_df):,}")
                                m2.metric("High risk (≥ 60%)", f"{int((probs >= 0.60).sum()):,}")
                                m3.metric("Average churn risk", f"{probs.mean():.1%}")

                                tier_filter = st.selectbox("Filter preview by risk tier", ["All", "High Risk", "Medium Risk", "Low Risk"])
                                view_df = out_df if tier_filter == "All" else out_df[out_df["Risk_Tier"] == tier_filter]
                                st.dataframe(
                                    view_df.sort_values("Churn_Probability", ascending=False).head(100),
                                    use_container_width=True,
                                    hide_index=True,
                                )
                                st.download_button(
                                    "Download scored CSV",
                                    data=out_df.to_csv(index=False).encode("utf-8"),
                                    file_name="scored_customers.csv",
                                    mime="text/csv",
                                    type="primary",
                                )
                    except Exception as exc:
                        st.error(f"Could not score CSV: {exc}")


# ── Page 3: Explore Data ───────────────────────────────────────
elif page == "Explore data":
    page_header(
        "Data Explorer",
        "Inspect distributions, category attrition rates, and two-way churn heatmaps across the dataset.",
    )

    with st.expander("Upload a custom CSV (optional — defaults to cleaned Telco dataset)"):
        uploaded = st.file_uploader("Upload CSV", type=["csv"], key="eda_upload")

    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
            source_label = uploaded.name
        except Exception as exc:
            st.error(f"Could not read CSV: {exc}")
            df = pd.DataFrame()
            source_label = ""
    else:
        df = default_df
        source_label = "data/cleaned_telco_churn.csv"

    if df.empty:
        st.warning("No dataset available.")
    else:
        st.caption(f"Source: `{source_label}`")
        a, b, c, d = st.columns(4)
        a.metric("Records", f"{len(df):,}")
        b.metric("Columns", len(df.columns))
        c.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
        d.metric("Churn rate", f"{(df['Churn'] == 'Yes').mean():.1%}" if "Churn" in df.columns else "N/A")

        quality = pd.DataFrame({
            "Data type": df.dtypes.astype(str),
            "Missing": df.isna().sum(),
            "Missing %": (df.isna().mean() * 100).round(2),
            "Unique": df.nunique(dropna=False),
        })

        numeric = df.select_dtypes(include=np.number).columns.tolist()
        categorical = df.select_dtypes(include=["object", "category", "bool", "str"]).columns.tolist()

        t_num, t_cat, t_heat, t_qual = st.tabs(["Numeric", "Categorical", "Cross-segment heatmap", "Data quality & preview"])

        with t_num:
            if numeric:
                selected = st.selectbox("Numeric feature", numeric, key="eda_num")
                color_arg = "Churn" if "Churn" in df.columns else None
                fig_num = px.histogram(
                    df,
                    x=selected,
                    color=color_arg,
                    nbins=30,
                    barmode="overlay",
                    opacity=0.75,
                    color_discrete_map={"No": BLUE, "Yes": CORAL},
                )
                fig_num.update_layout(yaxis_title="Customers")
                st.plotly_chart(style_plotly(fig_num, height=340), use_container_width=True)
                st.dataframe(df[numeric].describe().round(2), use_container_width=True)

        with t_cat:
            if categorical:
                selected_cat = st.selectbox("Categorical feature", categorical, key="eda_cat")
                if "Churn" in df.columns and selected_cat != "Churn":
                    cat_df = (
                        df.assign(**{selected_cat: df[selected_cat].fillna("Missing").astype(str)})
                        .groupby([selected_cat, "Churn"], as_index=False)
                        .size()
                    )
                    fig_cat = px.bar(
                        cat_df,
                        x=selected_cat,
                        y="size",
                        color="Churn",
                        barmode="group",
                        color_discrete_map={"No": BLUE, "Yes": CORAL},
                        labels={"size": "Customers"},
                    )
                else:
                    counts = df[selected_cat].fillna("Missing").astype(str).value_counts().head(20).reset_index()
                    counts.columns = [selected_cat, "Count"]
                    fig_cat = px.bar(counts, x=selected_cat, y="Count", color_discrete_sequence=[BLUE])
                st.plotly_chart(style_plotly(fig_cat, height=340), use_container_width=True)

        with t_heat:
            cat_no_target = [col for col in categorical if col != "Churn"]
            if "Churn" in df.columns and len(cat_no_target) >= 2:
                h1, h2 = st.columns(2)
                row_col = h1.selectbox("Rows", cat_no_target, index=cat_no_target.index("Contract") if "Contract" in cat_no_target else 0)
                col_options = [x for x in cat_no_target if x != row_col]
                col_col = h2.selectbox("Columns", col_options, index=col_options.index("InternetService") if "InternetService" in col_options else 0)

                pivot = (
                    df.assign(_churn=(df["Churn"] == "Yes").astype(float) * 100)
                    .pivot_table(index=row_col, columns=col_col, values="_churn", aggfunc="mean")
                    .round(1)
                )
                fig_hm = px.imshow(
                    pivot,
                    text_auto=".1f",
                    color_continuous_scale=["#EFF6FF", "#60A5FA", "#1D4ED8"],
                    labels=dict(color="Churn %"),
                    aspect="auto",
                )
                st.plotly_chart(style_plotly(fig_hm, height=340), use_container_width=True)
            else:
                st.info("Heatmap requires a `Churn` column and at least two categorical features.")

        with t_qual:
            st.markdown("#### Column diagnostics")
            st.dataframe(quality, use_container_width=True)
            st.markdown("#### Sample rows")
            st.dataframe(df.head(50), use_container_width=True, hide_index=True)
            st.download_button(
                "Download data quality CSV",
                data=quality.to_csv().encode("utf-8"),
                file_name="data_quality_report.csv",
                mime="text/csv",
            )


# ── Page 4: Model Laboratory ───────────────────────────────────
elif page == "Model laboratory":
    page_header(
        "Model Laboratory",
        "Benchmark classifiers, tune probability thresholds on the held-out test split, and inspect Logistic Regression weights.",
    )

    if results_df.empty:
        st.warning("Evaluation metrics not found. Run `python train_model.py` first.")
    else:
        col_table, col_chart = st.columns([1.15, 1.25], gap="medium")

        with col_table:
            with st.container(border=True):
                section_header("Held-out test comparison", "80/20 stratified split (1,407 test accounts)")
                st.dataframe(
                    results_df.style.format({
                        "Accuracy": "{:.1%}",
                        "Precision": "{:.1%}",
                        "Recall": "{:.1%}",
                        "F1 Score": "{:.3f}",
                        "ROC-AUC": "{:.3f}",
                    }),
                    use_container_width=True,
                    hide_index=True,
                )

        with col_chart:
            with st.container(border=True):
                section_header("Metrics across models", "Logistic Regression leads in ROC-AUC, Accuracy, and Precision")
                melted = results_df.melt(
                    id_vars="Model",
                    value_vars=["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"],
                    var_name="Metric",
                    value_name="Score",
                )
                fig_cmp = px.bar(
                    melted,
                    x="Metric",
                    y="Score",
                    color="Model",
                    barmode="group",
                    color_discrete_sequence=[BLUE, "#10B981", "#F59E0B"],
                )
                fig_cmp.update_yaxes(range=[0, 1.0])
                st.plotly_chart(style_plotly(fig_cmp, height=280), use_container_width=True)

        # Threshold Simulator
        if not threshold_df.empty:
            with st.container(border=True):
                section_header(
                    "Interactive decision threshold simulator (Logistic Regression)",
                    "Explore the precision-recall trade-off on the 1,407 held-out test records",
                )
                sel_thresh = st.select_slider(
                    "Classification threshold",
                    options=threshold_df["Threshold"].tolist(),
                    value=0.50 if 0.50 in threshold_df["Threshold"].tolist() else threshold_df["Threshold"].iloc[0],
                )
                row = threshold_df[threshold_df["Threshold"] == sel_thresh].iloc[0]

                tm1, tm2, tm3, tm4 = st.columns(4)
                tm1.metric("Accuracy", f"{row['Accuracy']:.1%}")
                tm2.metric("Precision", f"{row['Precision']:.1%}")
                tm3.metric("Recall", f"{row['Recall']:.1%}")
                tm4.metric("F1 Score", f"{row['F1 Score']:.3f}")

                c_left, c_right = st.columns([1.4, 1], gap="medium")
                with c_left:
                    fig_t = px.line(
                        threshold_df,
                        x="Threshold",
                        y=["Precision", "Recall", "F1 Score"],
                        color_discrete_map={"Precision": BLUE, "Recall": CORAL, "F1 Score": GREEN},
                    )
                    fig_t.add_vline(x=sel_thresh, line_dash="dash", line_color=MUTED)
                    fig_t.update_yaxes(range=[0, 1.0])
                    st.plotly_chart(style_plotly(fig_t, height=260), use_container_width=True)
                with c_right:
                    cm_df = pd.DataFrame(
                        [[int(row["TN"]), int(row["FP"])], [int(row["FN"]), int(row["TP"])]],
                        index=["Actual: Stayed", "Actual: Churned"],
                        columns=["Pred: Stay", "Pred: Churn"],
                    )
                    fig_cm = px.imshow(
                        cm_df,
                        text_auto=True,
                        color_continuous_scale=["#EFF6FF", "#2563EB"],
                        aspect="auto",
                    )
                    fig_cm.update_coloraxes(showscale=False)
                    st.plotly_chart(style_plotly(fig_cm, height=260), use_container_width=True)

        # Signed feature weights for active model
        weights_df = extract_model_weights(churn_model)
        if not weights_df.empty:
            with st.container(border=True):
                section_header(
                    "Active model feature weights",
                    "Standardized Logistic Regression coefficients: positive pushes toward churn, negative reduces churn",
                )
                top_w = weights_df.head(14).sort_values("Effect", ascending=True)
                top_w["Direction"] = np.where(top_w["Effect"] >= 0, "Increases churn risk", "Protective (reduces risk)")
                fig_w = px.bar(
                    top_w,
                    x="Effect",
                    y="Feature",
                    orientation="h",
                    color="Direction",
                    color_discrete_map={"Increases churn risk": CORAL, "Protective (reduces risk)": BLUE},
                )
                fig_w.update_layout(yaxis_title="", xaxis_title="Coefficient weight")
                st.plotly_chart(style_plotly(fig_w, height=390), use_container_width=True)


# ── Page 5: Info & Guide ───────────────────────────────────────
elif page == "Info & Guide":
    page_header(
        "Info & Documentation",
        "Everything you need to know about how RetainIQ scores churn risk, interprets customer features, and supports retention workflows.",
    )

    g1, g2 = st.columns(2, gap="medium")
    with g1:
        with st.container(border=True):
            section_header("How RetainIQ works", "End-to-end prediction pipeline")
            st.markdown(
                """
                1. **Data preparation (`clean_data.py`):** Strips whitespace, parses `TotalCharges` as numeric, drops duplicate or incomplete rows (`7,043 → 7,032` records), and removes `customerID`.
                2. **Preprocessing (`ColumnTransformer`):** Numerical columns use median imputation + `StandardScaler`; categorical columns use most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")`.
                3. **Active Classifier:** **Logistic Regression** (`max_iter=1000`, L2 regularization), selected for leading in **ROC-AUC (0.836)**, **Accuracy (80.4%)**, and **Precision (64.8%)** while producing calibrated probabilities and transparent feature attributions.
                """
            )
    with g2:
        with st.container(border=True):
            section_header("Risk tier guidelines", "Recommended retention team SLAs")
            st.markdown(status_badge("Low Risk · < 30%", "low"), unsafe_allow_html=True)
            st.caption("Healthy engagement. Keep on standard lifecycle communications and referral programs.")
            st.markdown(status_badge("Medium Risk · 30% – 59.9%", "medium"), unsafe_allow_html=True)
            st.caption("Early warning signals present (e.g., month-to-month billing or missing support add-ons). Send targeted incentives.")
            st.markdown(status_badge("High Risk · ≥ 60%", "high"), unsafe_allow_html=True)
            st.caption("Immediate outreach recommended. Prioritize contract conversion, autopay discounts, or account review.")

    st.write("")
    with st.container(border=True):
        section_header("Customer feature dictionary", "All 19 attributes used by the model")
        search_q = st.text_input("Filter features", placeholder="Search by feature name or category (e.g., Contract, Fiber, billing)...")

        feature_rows = [
            ("Customer", "gender", "Categorical", "Customer gender (Female, Male)"),
            ("Customer", "SeniorCitizen", "Binary (0/1)", "Whether the customer is 65 or older"),
            ("Customer", "Partner", "Categorical", "Whether the customer has a partner (Yes, No)"),
            ("Customer", "Dependents", "Categorical", "Whether the customer has dependents (Yes, No)"),
            ("Customer", "tenure", "Numeric", "Months the customer has stayed with the company (0–72)"),
            ("Services", "PhoneService", "Categorical", "Whether the customer has phone service (Yes, No)"),
            ("Services", "MultipleLines", "Categorical", "Multiple phone lines (Yes, No, No phone service)"),
            ("Services", "InternetService", "Categorical", "Internet provider type (Fiber optic, DSL, No)"),
            ("Services", "OnlineSecurity", "Categorical", "Online security add-on (Yes, No, No internet service)"),
            ("Services", "OnlineBackup", "Categorical", "Online backup add-on (Yes, No, No internet service)"),
            ("Services", "DeviceProtection", "Categorical", "Device protection add-on (Yes, No, No internet service)"),
            ("Services", "TechSupport", "Categorical", "Technical support add-on (Yes, No, No internet service)"),
            ("Services", "StreamingTV", "Categorical", "Streaming TV add-on (Yes, No, No internet service)"),
            ("Services", "StreamingMovies", "Categorical", "Streaming movies add-on (Yes, No, No internet service)"),
            ("Billing", "Contract", "Categorical", "Contract term (Month-to-month, One year, Two year)"),
            ("Billing", "PaperlessBilling", "Categorical", "Whether paperless billing is enabled (Yes, No)"),
            ("Billing", "PaymentMethod", "Categorical", "Electronic check, Mailed check, Bank transfer, or Credit card"),
            ("Billing", "MonthlyCharges", "Numeric ($)", "Amount billed to the customer each month"),
            ("Billing", "TotalCharges", "Numeric ($)", "Cumulative amount billed to the customer"),
        ]
        dict_df = pd.DataFrame(feature_rows, columns=["Group", "Feature", "Type", "Description"])
        if search_q.strip():
            mask = dict_df.apply(lambda c: c.astype(str).str.contains(search_q.strip(), case=False, na=False)).any(axis=1)
            dict_df = dict_df[mask]
        st.dataframe(dict_df, use_container_width=True, hide_index=True)

    with st.expander("Model limitations & responsible use"):
        st.markdown(
            """
            - **Probabilistic estimates:** Model scores reflect historical patterns in the Telco Customer Churn dataset and do not account for external factors (competitor promotions, outages, or support ticket sentiment).
            - **Data freshness:** Retrain the model (`python clean_data.py && python train_model.py`) whenever pricing tiers, contract structures, or customer demographics shift materially.
            - **CSV privacy:** Uploaded CSV files in *Explore data* and *Batch CSV scoring* are processed in-memory during your session and are not stored on disk.
            """
        )


# ── Footer ─────────────────────────────────────────────────────
st.write("")
st.divider()
f_left, f_right = st.columns([3, 1])
with f_left:
    st.caption("RetainIQ · Customer Churn Intelligence")
with f_right:
    st.caption("Active model: Logistic Regression")
