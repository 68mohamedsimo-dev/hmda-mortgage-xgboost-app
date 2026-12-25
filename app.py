import streamlit as st
import requests 
import numpy as np
import plotly.graph_objects as go
import shap
import os
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
st.set_page_config(page_title="HMDA Mortgage Underwriter", page_icon="🏦", layout="wide")
st.markdown("""
    <style>
    /* 1. Main Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
        padding: 1.8rem 2.2rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 20px rgba(15, 23, 42, 0.25);
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 2.0rem;
        font-weight: 700;
        color: #f8fafc;
    }
    .hero-banner p {
        margin: 0.4rem 0 0 0;
        font-size: 1.0rem;
        color: #93c5fd;
    }
    /* 2. Outer Form Container */
    [data-testid="stForm"] {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 16px;
        padding: 1.5rem;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
    }
    /* 3. The 3 Inner Lane Cards */
    [data-testid="stForm"] [data-testid="stVerticalBlockBorderWrapper"] {
        background: #ffffff;
        border: 1px solid #cbd5e1;
        border-radius: 12px;
        padding: 0.6rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
        transition: transform 0.15s ease, box-shadow 0.15s ease, border-color 0.15s ease;
    }
    [data-testid="stForm"] [data-testid="stVerticalBlockBorderWrapper"]:hover {
        border-color: #3b82f6;
        box-shadow: 0 6px 16px rgba(59, 130, 246, 0.12);
        transform: translateY(-2px);
    }
    /* 4. Input Labels & Subheaders */
    [data-testid="stWidgetLabel"] p {
        font-weight: 600 !important;
        color: #1e293b !important;
        font-size: 0.92rem !important;
    }
    [data-testid="stForm"] h3 {
        color: #0f172a;
        font-size: 1.15rem !important;
        border-bottom: 2px solid #e2e8f0;
        padding-bottom: 0.5rem;
        margin-bottom: 0.8rem;
    }
    /* 5. Text Inputs, Number Inputs & Dropdown Boxes */
    [data-baseweb="input"], [data-baseweb="select"] > div {
        border-radius: 8px !important;
        border: 1px solid #cbd5e1 !important;
        background-color: #f8fafc !important;
        transition: all 0.2s ease;
    }
    [data-baseweb="input"]:focus-within, [data-baseweb="select"] > div:focus-within {
        border-color: #2563eb !important;
        box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.15) !important;
        background-color: #ffffff !important;
    }
    /* 6. Primary Submit Button */
    [data-testid="stFormSubmitButton"] button {
        background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%) !important;
        color: white !important;
        font-weight: 700 !important;
        font-size: 1.05rem !important;
        padding: 0.75rem 1.5rem !important;
        border-radius: 10px !important;
        border: none !important;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.3) !important;
        transition: all 0.2s ease !important;
        margin-top: 0.5rem;
    }
    [data-testid="stFormSubmitButton"] button:hover {
        background: linear-gradient(135deg, #1d4ed8 0%, #1e40af 100%) !important;
        box-shadow: 0 6px 16px rgba(37, 99, 235, 0.45) !important;
        transform: translateY(-1px);
    }
    </style>
    <div class="hero-banner">
        <h1>🏦 HMDA Automated Underwriting & Risk Terminal</h1>
        <p>Production XGBoost Pipeline &bull; Strict <b>70.0% Approval Threshold</b> &bull; Real-Time ECOA / SHAP Adverse Action Audit</p>
    </div>
""", unsafe_allow_html=True)

with st.form("loan_form"):
    st.markdown("#### 👤 Borrower & Mortgage Application Profile")
    id_col1,id_col2 = st.columns(2,gap='medium')
    col1, col2, col3 = st.columns(3, gap="medium")
    full_name = id_col1.text_input("🪪 Borrower Full Name", placeholder="e.g. John Doe")
    national_id = id_col2.text_input("🔢 National ID / SSN", placeholder="e.g. NAT-984120")
    with col1:
        with st.container(border=True):
            st.subheader("🏠 Property & Ratios")
            debt_to_income_ratio = st.selectbox(
                "📊 Debt-to-Income (DTI) Ratio",
                options=["<20%", "20%-<30%", "30%-<36%", "36", "40", "43", "45", "49", "50%-60%", ">60%", "Exempt"],
                index=2,
                format_func=lambda x: {
                    "<20%": "🟢 <20% — Green Zone (Ultra Safe)",
                    "20%-<30%": "🟢 20%–30% — Green Zone (Safe)",
                    "30%-<36%": "🟢 30%–35% — Green Zone (Standard Safe)",
                    "36": "🟡 36% — Yellow-Green Zone (Normal Limit Start)",
                    "40": "🟡 40% — Yellow-Green Zone (Moderate Debt)",
                    "43": "🟡 43% — Qualified Mortgage (QM) Legal Cutoff",
                    "45": "🟠 45% — Orange Danger Zone (Needs Compensating Factors)",
                    "49": "🟠 49% — Orange Danger Zone (Max Manual Underwriting)",
                    "50%-60%": "🔴 50%–60% — Red Zone (High Risk / Likely Denial)",
                    ">60%": "🔴 >60% — Red Zone (Hard No / Severe Debt)",
                    "Exempt": "⚪ Exempt / Not Applicable"
                }[x]
            )
            st.caption("📐 **Loan-to-Value (LTV %):** Automatically calculated from *(Loan Amount ÷ Property Value) × 100*")
            property_value = st.text_input(
                "🏡 Appraised Property Value ($)",
                value="350000",
                placeholder="e.g. 350000 or Exempt",
                help="Total appraised value in USD, or 'Exempt'."
            )
            total_units = st.selectbox(
                "🏢 Total Dwelling Units",
                options=["1", "2", "3", "4", "5-24", "25-49", "50-99", "100-149", ">149"],
                index=0,
                format_func=lambda x: f"{x} Unit" if x == "1" else f"{x} Units"
            )
            loan_term = st.selectbox(
                "🗓️ Loan Term Duration",
                options=["180", "240", "300", "360", "480", "Exempt"],
                index=3,
                format_func=lambda x: {
                    "180": "15 Years (180 Months)",
                    "240": "20 Years (240 Months)",
                    "300": "25 Years (300 Months)",
                    "360": "30 Years — Standard (360 Months)",
                    "480": "40 Years — Extended (480 Months)",
                    "Exempt": "Exempt / Not Applicable"
                }[x]
            )
    with col2:
        with st.container(border=True):
            st.subheader("📋 Loan Classification")
            loan_type = st.selectbox(
                "🏛️ Loan Type / Guarantee",
                options=[1, 2, 3, 4],
                format_func=lambda x: {
                    1: "Conventional (Private)",
                    2: "FHA Insured (Federal Housing)",
                    3: "VA Guaranteed (Veterans)",
                    4: "USDA / FSA (Rural Housing)"
                }[x]
            )
            loan_purpose = st.selectbox(
                "🎯 Loan Purpose",
                options=[1, 2, 4, 31, 32, 5],
                format_func=lambda x: {
                    1: "Home Purchase",
                    2: "Home Improvement",
                    31: "Refinancing (Rate / Term)",
                    32: "Cash-Out Refinancing",
                    4: "Other Purpose",
                    5: "Not Applicable"
                }[x]
            )
            lien_status = st.selectbox(
                "🔒 Lien Priority Status",
                options=[1, 2],
                format_func=lambda x: {
                    1: "First Lien (Primary Mortgage)",
                    2: "Subordinate Lien (Second / HELOC)"
                }[x]
            )
            occupancy_type = st.selectbox(
                "🔑 Occupancy Type",
                options=[1, 2, 3],
                format_func=lambda x: {
                    1: "Principal Residence (Owner-Occupied)",
                    2: "Second / Vacation Home",
                    3: "Investment / Rental Property"
                }[x]
            )
            construction_method = st.selectbox(
                "🏗️ Construction Method",
                options=[1, 2],
                format_func=lambda x: {
                    1: "Site-Built Home",
                    2: "Manufactured / Prefab Home"
                }[x]
            )
    with col3:
        with st.container(border=True):
            st.subheader("💰 Financials & Location")
            loan_amount = st.number_input(
                "💳 Requested Loan Amount ($)",
                min_value=1000.0,
                value=280000.0,
                step=5000.0,
                format="%.0f"
            )
            income = st.text_input(
                "💵 Gross Annual Income ($ Thousands)",
                value="95.0",
                placeholder="e.g. 95.0 ($95k) or leave blank",
                help="Enter 95.0 for $95,000/yr. Negative for business loss. Leave blank if streamlined/exempt."
            )
            tract_to_msa_income_percentage = st.text_input(
                "📍 Census Tract-to-MSA Income (%)",
                value="110.0",
                placeholder="e.g. 110.0 or leave blank",
                help="100% = average metro neighborhood income; >100% = higher-income tract."
            )
            
        st.caption("💡 **Underwriter Tip:** Leave *Income* blank or set *LTV / Property Value* to `Exempt` for streamlined FHA/VA applications.")
        submitted = st.form_submit_button("⚡ Run Underwriting & SHAP Audit", type="primary", use_container_width=True)
if submitted: # THIS FUNCTION IS MADE SO IT CONVERTS ANY INCOME OR tract_to_msa_income_percentage TO RETURN NONE 
    if not full_name.strip() or not national_id.strip():
        st.error("⚠️ Borrower Full Name and National ID are required before running underwriting.")
        st.stop()
    def parse_optional_float(val):
        if val is None or str(val).strip() == "" or str(val).strip().lower() == "exempt":
            return None
        return float(val)
    try:
        loan_to_value_ratio = round((loan_amount / float(property_value.strip())) * 100,2)  
    except(ValueError,ZeroDivisionError):
        loan_to_value_ratio = "Exempt"      

    payload = {
        "full_name":full_name.strip(),
        "national_id":national_id.strip(),
        "debt_to_income_ratio": debt_to_income_ratio,
        "loan_to_value_ratio": loan_to_value_ratio,
        "property_value": property_value,
        "total_units": total_units,
        "loan_term": loan_term,
        "loan_type": loan_type,
        "loan_purpose": loan_purpose,
        "lien_status": lien_status,
        "occupancy_type": occupancy_type,
        "construction_method": construction_method,
        "loan_amount": loan_amount,
        "income": parse_optional_float(income),
        "tract_to_msa_income_percentage": parse_optional_float(tract_to_msa_income_percentage),
    }
        #DISPLAYS A CLEAR ANIMATION SPINNER
    with st.spinner("Running XGBoost Underwriting & TreeSHAP Audit..."):
            #SEND POST REQUEST TO PORT 8000 , CHANGE THE PYTHON DICTIONARY TO JSON FORMAT
            response = requests.post(f"{API_URL}/predict", json=payload)
            #PARSE THE JSON FORMAT COMING FROM API TO PYTHON DICTIONARY
            data = response.json()
    prob = data["approval_probability"]
    decision = data["decision"]
    base_val = data["base_value"]
    shap_vals = np.array(data["shap_values"])
    feat_names = data["feature_names"]
    feat_vals = data["feature_values"]    
    #APPLYING THE SIGMOID FUNCTION TO TURN LOG ODDS TO PROBABILITY
    base_prob = 1 / (1+np.exp(-base_val))
    #CALCULATE THE HOW THE CUSTOMER SHIFTED FROM THE BASE_LINE
    total_prob_shift = (prob - base_prob) * 100
    #SUM THE TOTALS OF LOGODDS OF SHAP VALUES
    total_log_odds_shift = np.sum(shap_vals)
    #CONVERTING THE LOGODDS TO SHAP VALUE AND IF VALUES IS DIVIDED BY ZERO THEN RETURN ARRAY OF ZEROS AS A SAFE GUARD
    shap_pct = total_prob_shift * (shap_vals/total_log_odds_shift) if total_log_odds_shift != 0 else np.zeros_like(shap_vals)
    #CONVERTING FINAL PROBABILITY TO PERCENTAGE
    final_prob_pct = prob * 100
    st.divider()
    if decision == "Approved":
        st.success(f"✅ **UNDERWRITING VERDICT: LOAN APPROVED** — Approval Probability is **{final_prob_pct:.1f}%** (exceeds strict 70.0% policy threshold).")
    else:
        st.error(f"🚨 **UNDERWRITING VERDICT: ADVERSE ACTION / DENIED** — Approval Probability is **{final_prob_pct:.1f}%** (falls below strict 70.0% policy threshold).")
    kpi1, kpi2, kpi3 = st.columns(3)
    kpi1.metric("Final Approval Probability", f"{final_prob_pct:.1f}%", f"{total_prob_shift:+.1f}% vs. Baseline")
    kpi2.metric("Bank Baseline Probability", f"{base_prob * 100:.1f}%", "Average Applicant Starting Chance", delta_color="off")
    kpi3.metric("Underwriting Policy Cutoff", "70.0%", f"{final_prob_pct - 70.0:+.1f}% Margin to Cutoff")
    order = np.argsort(np.abs(shap_pct))
    sorted_pct = shap_pct[order]
    sorted_labels = [f"{feat_names[i]} = {feat_vals[i]}" for i in order]
    sorted_text = [f"{val:+.1f}%" for val in sorted_pct]
    fig = go.Figure(go.Waterfall(
        orientation="h",
        measure=["absolute"] + ["relative"] * len(sorted_pct) + ["total"],
        y=["Baseline Starting Chance"] + sorted_labels + ["Final Approval Chance"],
        x=[base_prob * 100] + sorted_pct.tolist() + [0],
        text=[f"{base_prob * 100:.1f}%"] + sorted_text + [f"{final_prob_pct:.1f}%"],
        textposition="outside",
        decreasing={"marker": {"color": "#ef4444"}},
        increasing={"marker": {"color": "#10b981"}},
        totals={"marker": {"color": "#1e3a8a"}},
        connector={"line": {"color": "#94a3b8", "width": 1, "dash": "dot"}}
    ))
    fig.update_layout(
        title="📊 Single-Client SHAP Waterfall Audit (% Probability Impact per Feature)",
        xaxis_title="Approval Probability (%)",
        height=600,
        margin=dict(l=20, r=60, t=50, b=20),
        plot_bgcolor="#ffffff",
        xaxis=dict(range=[0, 108], gridcolor="#e2e8f0")
    )
    st.plotly_chart(fig, use_container_width=True)
st.divider()
st.subheader("🔍 Borrower Audit & History Lookup")
# 3-column audit bar: Borrower National ID | Masked Officer API Key | Search Button
search_col1, search_col2, search_col3 = st.columns([2, 2, 1])
search_national_id = search_col1.text_input("🔢 Enter Borrower National ID / SSN to Audit", placeholder="e.g. NAT-984120")
# type="password" masks the typed key on screen (••••••)
officer_api_key = search_col2.text_input("🔑 Officer API Key", type="password", placeholder="Enter officer passcode")
search_clicked = search_col3.button("🔎 Search Borrower History", use_container_width=True)
if search_clicked:
    if not search_national_id.strip():
        st.warning("⚠️ Please enter a National ID / SSN to search.")
    else:
        headers = {"X-API-Key": officer_api_key.strip()}
        history_res = requests.get(f"{API_URL}/history/{search_national_id.strip()}",headers=headers)
          # Handle 401 Unauthorized cleanly instead of crashing when parsing JSON
        if history_res.status_code == 401:
            st.error("🔒 Unauthorized: Invalid or missing Officer API Key.")
        else:
            history = history_res.json()["history"]
            if not history:
                st.info(f"ℹ️ No past loan applications found for National ID: **{search_national_id.strip()}**")
            else:
                st.success(f"✅ Found **{len(history)}** application(s) for **{history[0]['full_name']}** (`{search_national_id.strip()}`)")
                st.dataframe(history, use_container_width=True)      

