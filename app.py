import os
import numpy as np
import pandas as pd
import joblib
import streamlit as st

# Import helper from your training script (same folder)
from loan_default import load_credit_data, MODEL_PATH

# ----------------------------
# Page config + basic styling
# ----------------------------
st.set_page_config(
    page_title="Loan Default Risk Checker",
    page_icon="💳",
    layout="wide"
)

st.markdown(
    """
    <style>
    .big-title {font-size: 34px; font-weight: 800; margin-bottom: 0;}
    .subtle {color: #666; margin-top: 0;}
    .card {
        padding: 16px;
        border-radius: 14px;
        border: 1px solid #eee;
        background: #fafafa;
    }
    .small {font-size: 13px; color: #666;}
    </style>
    """,
    unsafe_allow_html=True
)

# ----------------------------
# Caching
# ----------------------------
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data_bundle():
    bundle = load_credit_data()
    return bundle.X, bundle.y

# ----------------------------
# Friendly label mappings
# ----------------------------
CHECKING_STATUS_HELP = {
    "< 0 DM": "Overdrawn / negative balance",
    "0 <= ... < 200 DM": "Low balance (0–200 DM)",
    "200 <= ... < 500 DM": "Medium balance (200–500 DM)",
    ">= 500 DM": "High balance (500+ DM)",
    "no checking account": "No checking account",
}

SAVINGS_HELP = {
    "< 100 DM": "Low savings (<100 DM)",
    "100 <= ... < 500 DM": "Savings 100–500 DM",
    "500 <= ... < 1000 DM": "Savings 500–1000 DM",
    ">= 1000 DM": "High savings (1000+ DM)",
    "no savings account": "No savings account",
    "unknown": "Unknown / not provided",
}

def pretty_option(raw_value: str, mapping: dict):
    return mapping.get(raw_value, raw_value)

def inverse_lookup(pretty: str, mapping: dict):
    for k, v in mapping.items():
        if v == pretty:
            return k
    return pretty

# ----------------------------
# Load model + data schema
# ----------------------------
model = load_model()
X_full, y_full = load_data_bundle()

st.markdown('<div class="big-title">💳 Loan Default Risk Checker</div>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtle">Educational demo: estimates default risk probability using a ML model trained on a German credit-style dataset.</p>',
    unsafe_allow_html=True
)

if model is None:
    st.error("Model not found. Train it first: `python loan_default.py train`")
    st.stop()

# Identify numeric/categorical columns
cat_cols = [c for c in X_full.columns if X_full[c].dtype == "object"]
num_cols = [c for c in X_full.columns if c not in cat_cols]

# Defaults
num_median = X_full[num_cols].median(numeric_only=True)
cat_mode = X_full[cat_cols].mode(dropna=True).iloc[0] if len(cat_cols) else pd.Series(dtype=object)

def get_categories(col):
    vals = X_full[col].dropna().astype(str).unique().tolist()
    return sorted(vals)

def cat_select(col, label, help_text=None):
    if col not in X_full.columns:
        return np.nan
    opts = get_categories(col)
    default_val = str(cat_mode.get(col, opts[0]))
    default_idx = opts.index(default_val) if default_val in opts else 0
    return st.selectbox(label, options=opts, index=default_idx, help=help_text)

# ----------------------------
# Sidebar: Decision Policy (educational)
# ----------------------------
st.sidebar.header("🧭 Decision Policy (Educational)")
st.sidebar.markdown(
    "In real fintech systems, **risk teams** define approval / reject thresholds.\n\n"
    "Here we show it for learning."
)

approve_threshold = 0.20
reject_threshold = 0.50

with st.sidebar.expander("Advanced Risk Settings (educational)", expanded=False):
    st.warning(
        "These parameters are controlled by risk management teams in real-world applications.\n"
        "Changing them here is for education only."
    )
    approve_threshold = st.slider("Approve threshold (low risk)", 0.01, 0.49, approve_threshold, 0.01)
    reject_threshold = st.slider("Reject threshold (high risk)", 0.51, 0.99, reject_threshold, 0.01)

    if approve_threshold >= reject_threshold:
        st.error("Approve threshold must be LOWER than reject threshold.")

st.sidebar.caption(
    f"Decision bands:\n"
    f"- Approve if risk ≤ **{approve_threshold:.2f}**\n"
    f"- Manual review if **{approve_threshold:.2f} < risk < {reject_threshold:.2f}**\n"
    f"- Reject if risk ≥ **{reject_threshold:.2f}**"
)

# ----------------------------
# Layout: Tabs
# ----------------------------
tab1, tab2 = st.tabs(["🧾 Applicant Inputs", "ℹ️ Help / Explanations"])

with tab2:
    st.markdown("### What do these fields mean?")
    st.info(
        "**Installment rate (1–4):** how heavy the monthly installment is compared to income. Higher = bigger burden.\n\n"
        "**Number of existing credits:** how many credit lines the person already has (past/current). More credits can increase exposure.\n\n"
        "**Present residence (1–4):** how long the person has lived at their current address. Higher = more stable.\n\n"
        "**Checking / Savings (DM ranges):** these are categories from the original dataset (German Marks). "
        "In a real product you’d replace them with modern EUR-based ranges."
    )
    st.markdown("### Educational note")
    st.write(
        "This is a simplified ML demo. Real lending decisions require additional checks: "
        "income verification, debt-to-income, affordability, fraud checks, regulation compliance, etc."
    )

# ----------------------------
# Main Inputs + Result
# ----------------------------
with tab1:
    left, right = st.columns([1.25, 1])

    with left:
        st.markdown("### 📝 Applicant inputs")
        st.markdown('<div class="card">', unsafe_allow_html=True)

        # Core numeric inputs (discrete where needed)
        duration = st.number_input(
            "Loan duration (months)",
            min_value=1, max_value=120,
            value=int(num_median.get("duration", 24)),
            step=1
        )

        amount = st.number_input(
            "Loan amount",
            min_value=0,
            value=int(num_median.get("amount", 3000)),
            step=100
        )

        age = st.number_input(
            "Applicant age",
            min_value=18, max_value=100,
            value=int(num_median.get("age", 35)),
            step=1
        )

        installment_rate = st.selectbox(
            "Installment rate (1–4)",
            options=[1, 2, 3, 4],
            index=int(max(0, min(3, int(num_median.get("installment_rate", 2)) - 1))),
            help="Higher = heavier monthly installment compared to income."
        )

        number_credits = st.number_input(
            "Number of existing credits",
            min_value=0, max_value=10,
            value=int(num_median.get("number_credits", 1)),
            step=1,
            help="How many active/past credit lines already exist."
        )

        # Discrete stability fields
        present_residence = None
        if "present_residence" in X_full.columns:
            present_residence = st.selectbox(
                "Present residence (1–4)",
                options=[1, 2, 3, 4],
                index=0,
                help="How long the applicant has lived at the current address. Higher = more stable."
            )

        people_liable = None
        if "people_liable" in X_full.columns:
            people_liable = st.selectbox(
                "People liable (1–2)",
                options=[1, 2],
                index=0,
                help="Number of dependents / people financially supported."
            )

        # Checking account status (friendly labels)
        status = np.nan
        if "status" in X_full.columns:
            raw_status_opts = get_categories("status")
            pretty_status_opts = [pretty_option(v, CHECKING_STATUS_HELP) for v in raw_status_opts]
            status_pretty = st.selectbox("Checking account status", options=pretty_status_opts)
            status = inverse_lookup(status_pretty, CHECKING_STATUS_HELP)

        # Savings (friendly labels)
        savings = np.nan
        if "savings" in X_full.columns:
            raw_savings_opts = get_categories("savings")
            pretty_savings_opts = [pretty_option(v, SAVINGS_HELP) for v in raw_savings_opts]
            savings_pretty = st.selectbox("Savings level", options=pretty_savings_opts)
            savings = inverse_lookup(savings_pretty, SAVINGS_HELP)

        # Main categoricals
        credit_history = cat_select("credit_history", "Credit history")
        purpose = cat_select("purpose", "Loan purpose")
        employment_duration = cat_select("employment_duration", "Employment duration")
        housing = cat_select("housing", "Housing")
        job = cat_select("job", "Job type")
        telephone = cat_select("telephone", "Telephone")
        foreign_worker = cat_select("foreign_worker", "Foreign worker")

        # Additional fields (recommended) — NOW ACTUALLY HAS INPUTS
        extra_values = {}
        with st.expander("Additional fields (recommended)", expanded=False):
            st.caption("These exist in the dataset and can affect risk estimation.")
            # Only show if columns exist in the dataset
            if "personal_status_sex" in X_full.columns:
                extra_values["personal_status_sex"] = cat_select(
                    "personal_status_sex",
                    "Personal status / sex",
                    help_text="Dataset category combining marital status and sex."
                )
            if "other_debtors" in X_full.columns:
                extra_values["other_debtors"] = cat_select(
                    "other_debtors",
                    "Other debtors / guarantors",
                    help_text="Whether there are co-applicants/guarantors."
                )
            if "property" in X_full.columns:
                extra_values["property"] = cat_select(
                    "property",
                    "Property",
                    help_text="Type of property/assets owned (dataset category)."
                )
            if "other_installment_plans" in X_full.columns:
                extra_values["other_installment_plans"] = cat_select(
                    "other_installment_plans",
                    "Other installment plans",
                    help_text="Other active installment plans (dataset category)."
                )

        run_btn = st.button("🔎 Evaluate risk", type="primary")
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown("### 📊 Risk result")
        result_box = st.container()

    # ----------------------------
    # Build input row + predict
    # ----------------------------
    if run_btn:
        row = {c: np.nan for c in X_full.columns}

        # Core numerics
        if "duration" in row: row["duration"] = int(duration)
        if "amount" in row: row["amount"] = float(amount)
        if "age" in row: row["age"] = int(age)
        if "installment_rate" in row: row["installment_rate"] = int(installment_rate)
        if "number_credits" in row: row["number_credits"] = int(number_credits)

        # Discrete extras
        if present_residence is not None and "present_residence" in row:
            row["present_residence"] = int(present_residence)
        if people_liable is not None and "people_liable" in row:
            row["people_liable"] = int(people_liable)

        # Key categoricals
        if "status" in row: row["status"] = status
        if "savings" in row: row["savings"] = savings

        for k, v in {
            "credit_history": credit_history,
            "purpose": purpose,
            "employment_duration": employment_duration,
            "housing": housing,
            "job": job,
            "telephone": telephone,
            "foreign_worker": foreign_worker,
        }.items():
            if k in row:
                row[k] = v

        # Additional recommended fields
        for k, v in extra_values.items():
            if k in row:
                row[k] = v

        sample = pd.DataFrame([row], columns=X_full.columns)

        # Predict probability of "bad credit" (default)
        proba = float(model.predict_proba(sample)[:, 1][0])

        if proba <= approve_threshold:
            decision = "✅ APPROVE"
            decision_color = "green"
            explanation = "Low predicted default risk."
        elif proba >= reject_threshold:
            decision = "❌ REJECT"
            decision_color = "red"
            explanation = "High predicted default risk."
        else:
            decision = "🟡 MANUAL REVIEW"
            decision_color = "orange"
            explanation = "Borderline risk — a human review is recommended."

        with result_box:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.metric("Default risk probability", f"{proba:.3f}")
            st.progress(min(max(proba, 0.0), 1.0))
            st.markdown(f"### Decision: :{decision_color}[{decision}]")
            st.write(explanation)
            st.caption(
                "Educational demo. Real approvals require many more checks (income verification, DTI, affordability, fraud, regulation, etc.)."
            )
            st.markdown("</div>", unsafe_allow_html=True)

        with st.expander("Show input row (debug)"):
            st.dataframe(sample)

# Footer / signature
st.markdown("---")
st.markdown(
    "<p class='small'>Built by <b>Dimitris Gkoutzouvelidis</b> — Loan Default Risk Predictor (Educational Demo)</p>",
    unsafe_allow_html=True
)
