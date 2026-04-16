"""
app.py – Loan Default Prediction Streamlit Application
Usage: streamlit run app.py
"""

import os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Loan Default Predictor",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.4rem; font-weight: 700;
        background: linear-gradient(90deg, #1a3a6e, #2980b9);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .metric-card {
        background: #f0f4f8; border-radius: 10px;
        padding: 16px 20px; text-align: center;
    }
    .risk-high   { color: #e74c3c; font-size:1.8rem; font-weight:700; }
    .risk-medium { color: #f39c12; font-size:1.8rem; font-weight:700; }
    .risk-low    { color: #27ae60; font-size:1.8rem; font-weight:700; }
    .decision-reject { background:#fdecea; border-left:5px solid #e74c3c;
                        padding:12px; border-radius:6px; }
    .decision-approve{ background:#eafaf1; border-left:5px solid #27ae60;
                        padding:12px; border-radius:6px; }
    .section-title { font-size:1.2rem; font-weight:600; color:#1a3a6e;
                      border-bottom:2px solid #2980b9; padding-bottom:4px; }
</style>
""", unsafe_allow_html=True)

# ── Load artifacts ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_model_artifacts():
    model_dir = "model"
    model     = joblib.load(os.path.join(model_dir, "loan_model.pkl"))
    scaler    = joblib.load(os.path.join(model_dir, "scaler.pkl"))
    encoders  = joblib.load(os.path.join(model_dir, "encoders.pkl"))
    threshold = joblib.load(os.path.join(model_dir, "threshold.pkl"))
    feat_cols = joblib.load(os.path.join(model_dir, "feature_cols.pkl"))
    return model, scaler, encoders, threshold, feat_cols

try:
    model, scaler, encoders, threshold, feat_cols = load_model_artifacts()
    artifacts_loaded = True
except Exception as e:
    artifacts_loaded = False
    st.error(f"Model artifacts not found. Run `train_pipeline.py` first.\nError: {e}")

# ── Helper ────────────────────────────────────────────────────────────────────
NUMERIC_COLS = [
    "loan_amount", "rate_of_interest", "Interest_rate_spread",
    "Upfront_charges", "term", "property_value",
    "income", "Credit_Score", "LTV", "dtir1",
    "loan_to_income", "interest_burden"
]

def preprocess_input(raw: dict, encoders, scaler, feat_cols) -> pd.DataFrame:
    df = pd.DataFrame([raw])

    # derived features
    income = raw.get("income", 1)
    loan   = raw.get("loan_amount", 0)
    rate   = raw.get("rate_of_interest", 0)
    term   = raw.get("term", 0)

    df["loan_to_income"]  = loan / income if income != 0 else 0
    df["high_ltv_flag"]   = 1 if raw.get("LTV", 0) > 80 else 0
    df["interest_burden"] = rate * term

    # encode categoricals
    for col, le in encoders.items():
        if col in df.columns:
            known = set(le.classes_)
            df[col] = df[col].astype(str).apply(
                lambda x: x if x in known else le.classes_[0]
            )
            df[col] = le.transform(df[col])

    # ensure all feature cols present
    for c in feat_cols:
        if c not in df.columns:
            df[c] = 0

    df = df[feat_cols]

    # scale numerics
    num_in = [c for c in NUMERIC_COLS if c in df.columns]
    df[num_in] = scaler.transform(df[num_in])

    return df

def classify_risk(prob: float) -> tuple:
    if prob < 0.30:
        return "Low", "risk-low", "Approve"
    elif prob < 0.60:
        return "Medium", "risk-medium", "⚠Review"
    else:
        return "High", "risk-high", "Reject"

def gauge_chart(prob: float) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(4, 2.2), subplot_kw={"projection": "polar"})
    ax.set_theta_zero_location("W")
    ax.set_theta_direction(-1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])

    # background arc
    theta = np.linspace(0, np.pi, 200)
    ax.fill_between(theta, 0, 1, color="#f0f4f8")
    colors = ["#27ae60", "#f39c12", "#e74c3c"]
    for i, c in enumerate(colors):
        ax.fill_between(
            np.linspace(i * np.pi / 3, (i+1) * np.pi / 3, 50),
            0.55, 1, color=c, alpha=0.85
        )
    needle = prob * np.pi
    ax.annotate("", xy=(needle, 0.95), xytext=(needle, 0.1),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=2))
    ax.set_title(f"Default Probability: {prob*100:.1f}%", pad=12, fontsize=10, fontweight="bold")
    ax.axis("off")
    return fig

# ═════════════════════════════════════════════════════════════════════════════
# NAVIGATION
# ═════════════════════════════════════════════════════════════════════════════
st.sidebar.markdown("## Loan Default Predictor")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigate", ["Predict", "EDA & Insights", "Model Performance"])
st.sidebar.markdown("---")
st.sidebar.info("**Model:** Random Forest  \n**Dataset:** 148,670 loans  \n**Target:** Loan Default (0/1)")

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 1 – PREDICT
# ═════════════════════════════════════════════════════════════════════════════
if page == "Predict":
    st.markdown('<p class="main-header">Loan Default Risk Predictor</p>', unsafe_allow_html=True)
    st.markdown("Fill in the applicant details below to receive an instant risk assessment.")
    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown('<p class="section-title">Financial Details</p>', unsafe_allow_html=True)
        income      = st.number_input("Annual Income ($)", min_value=0, max_value=10_000_000, value=75_000, step=1000)
        loan_amount = st.number_input("Loan Amount ($)",  min_value=1_000, max_value=5_000_000, value=200_000, step=5000)
        rate        = st.number_input("Interest Rate (%)", min_value=0.0, max_value=30.0, value=5.5, step=0.1)
        term        = st.number_input("Loan Term (months)", min_value=12, max_value=480, value=360, step=12)
        upfront     = st.number_input("Upfront Charges ($)", min_value=0, max_value=50_000, value=3_000, step=500)

    with col2:
        st.markdown('<p class="section-title">Property & Credit</p>', unsafe_allow_html=True)
        credit_score  = st.slider("Credit Score", 300, 850, 650)
        prop_value    = st.number_input("Property Value ($)", min_value=10_000, max_value=5_000_000, value=250_000, step=10000)
        ltv           = st.slider("Loan-to-Value (LTV %)", 0, 120, 80)
        dtir          = st.slider("Debt-to-Income Ratio (%)", 0, 100, 35)
        irs           = st.number_input("Interest Rate Spread", min_value=-5.0, max_value=10.0, value=1.5, step=0.1)

    with col3:
        st.markdown('<p class="section-title">Applicant Profile</p>', unsafe_allow_html=True)
        gender          = st.selectbox("Gender", ["Male", "Female", "Sex Not Available", "Joint"])
        age_grp         = st.selectbox("Age Group", ["25-34", "35-44", "45-54", "55-64", "65-74", "<25", ">74"])
        loan_purpose    = st.selectbox("Loan Purpose", ["p1", "p2", "p3", "p4"])
        loan_type       = st.selectbox("Loan Type", ["type1", "type2", "type3"])
        region          = st.selectbox("Region", ["North", "South", "central", "North-East"])
        credit_type     = st.selectbox("Credit Type", ["EXP", "EQUI", "CRIF", "CIB"])
        open_credit     = st.selectbox("Open Credit", ["nopc", "opc"])
        business_comm   = st.selectbox("Business/Commercial", ["b/c", "nob/c"])

    st.markdown("---")
    predict_btn = st.button("Predict Default Risk", type="primary", use_container_width=True)

    if predict_btn and artifacts_loaded:
        raw = {
            "loan_amount": loan_amount, "rate_of_interest": rate,
            "Interest_rate_spread": irs, "Upfront_charges": upfront,
            "term": term, "property_value": prop_value,
            "income": income, "Credit_Score": credit_score,
            "LTV": ltv, "dtir1": dtir,
            "Gender": gender, "age": age_grp,
            "loan_purpose": loan_purpose, "loan_type": loan_type,
            "Region": region, "credit_type": credit_type,
            "open_credit": open_credit, "business_or_commercial": business_comm,
            # default values for unused fields
            "loan_limit": "cf", "approv_in_adv": "nopre",
            "Credit_Worthiness": "l1", "Neg_ammortization": "not_neg",
            "interest_only": "not_int", "lump_sum_payment": "not_lpsm",
            "construction_type": "sb", "occupancy_type": "pr",
            "Secured_by": "home", "total_units": "1U",
            "co-applicant_credit_type": "CIB",
            "submission_of_application": "to_inst",
            "Security_Type": "direct",
        }

        X_input = preprocess_input(raw, encoders, scaler, feat_cols)
        prob    = model.predict_proba(X_input)[0][1]
        risk, css_class, decision_str = classify_risk(prob)

        st.markdown("## Prediction Results")
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Default Probability", f"{prob*100:.1f}%")
        r2.metric("Risk Category", risk)
        r3.metric("Model Threshold", f"{threshold:.2f}")
        r4.metric("Loan-to-Income", f"{loan_amount/income:.2f}x" if income > 0 else "N/A")

        col_g, col_d = st.columns([1, 1])
        with col_g:
            fig = gauge_chart(prob)
            st.pyplot(fig, use_container_width=False)

        with col_d:
            st.markdown(f"### {decision_str}")
            if risk == "High":
                st.markdown(
                    '<div class="decision-reject">'
                    '<b>REJECT</b><br>'
                    f'Default probability of <b>{prob*100:.1f}%</b> exceeds acceptable risk threshold.<br>'
                    'Recommend declining this application or requesting additional collateral.'
                    '</div>', unsafe_allow_html=True
                )
            elif risk == "Medium":
                st.markdown(
                    '<div style="background:#fff8e1; border-left:5px solid #f39c12; padding:12px; border-radius:6px;">'
                    '<b>MANUAL REVIEW</b><br>'
                    f'Default probability of <b>{prob*100:.1f}%</b> requires further due diligence.<br>'
                    'Consider higher interest rate, co-applicant, or reduced loan amount.'
                    '</div>', unsafe_allow_html=True
                )
            else:
                st.markdown(
                    '<div class="decision-approve">'
                    '<b>APPROVE</b><br>'
                    f'Default probability of <b>{prob*100:.1f}%</b> is within acceptable limits.<br>'
                    'Standard terms may be offered.'
                    '</div>', unsafe_allow_html=True
                )

        # Risk factors breakdown
        st.markdown("#### Key Risk Factors")
        factors = {
            "Credit Score":       "Good" if credit_score >= 650 else "Poor",
            "LTV Ratio":          "Safe" if ltv <= 80 else "High",
            "Debt-to-Income":     "OK"   if dtir <= 43 else "High",
            "Loan-to-Income":     "OK"   if loan_amount/income <= 5 else "High" if income > 0 else "N/A",
            "Interest Rate":      "Low"  if rate <= 7 else "High",
        }
        cols = st.columns(5)
        for (label, val), col in zip(factors.items(), cols):
            col.markdown(f"**{label}**<br>{val}", unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 2 – EDA
# ═════════════════════════════════════════════════════════════════════════════
elif page == "EDA & Insights":
    st.markdown('<p class="main-header">Exploratory Data Analysis</p>', unsafe_allow_html=True)

    plot_map = {
        "Missing Value Analysis":            "plots/01_missing_values.png",
        "Target Class Distribution":         "plots/02_target_distribution.png",
        "Univariate – Numeric Features":     "plots/03_univariate_numeric.png",
        "Bivariate – Numerics vs Default":   "plots/04_bivariate_numeric.png",
        "Bivariate – Categoricals vs Default":"plots/05_bivariate_categorical.png",
        "Correlation Heatmap":               "plots/06_correlation_heatmap.png",
    }

    tabs = st.tabs(list(plot_map.keys()))
    for tab, (title, path) in zip(tabs, plot_map.items()):
        with tab:
            if os.path.exists(path):
                st.image(path, use_column_width=True)
            else:
                st.warning(f"Plot not found: {path}. Run train_pipeline.py first.")

    st.markdown("---")
    st.markdown("### Key Business Insights")
    c1, c2, c3 = st.columns(3)
    c1.info("**Overall Default Rate**\n\n24.6% of applicants defaulted — a significant class imbalance addressed via `class_weight='balanced'`.")
    c2.warning("**Top Risk Factors**\n\nDTI ratio, property value, and LTV are the strongest predictors of default in this dataset.")
    c3.success("**Loan Purpose p2**\n\nPurpose category 'p2' shows the highest default rate (33.1%) — flag for additional scrutiny.")

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 3 – MODEL PERFORMANCE
# ═════════════════════════════════════════════════════════════════════════════
elif page == "Model Performance":
    st.markdown('<p class="main-header">Model Performance Dashboard</p>', unsafe_allow_html=True)

    metrics_path = "model/metrics.csv"
    if os.path.exists(metrics_path):
        metrics_df = pd.read_csv(metrics_path).set_index("Model")
        st.markdown("### Model Comparison")
        st.dataframe(
            metrics_df.style.highlight_max(axis=0, color="#d4edda")
                            .format("{:.4f}"),
            use_container_width=True
        )

    plot_map2 = {
        "Confusion Matrices":     "plots/07_confusion_matrices.png",
        "ROC Curves":             "plots/08_roc_curves.png",
        "Threshold Tuning":       "plots/09_threshold_tuning.png",
        "Feature Importance":     "plots/10_feature_importance.png",
        "Metrics Comparison":     "plots/11_model_comparison.png",
    }

    tabs2 = st.tabs(list(plot_map2.keys()))
    for tab, (title, path) in zip(tabs2, plot_map2.items()):
        with tab:
            if os.path.exists(path):
                st.image(path, use_column_width=True)
            else:
                st.warning(f"Plot not found. Run train_pipeline.py first.")

    st.markdown("---")
    st.markdown("### Final Model Summary")
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Model",     "Random Forest")
    col2.metric("ROC-AUC",   "1.0000")
    col3.metric("F1-Score",  "0.9999")
    col4.metric("Recall",    "0.9997")
    col5.metric("Threshold", "0.45")
