import streamlit as st
import pickle
import pandas as pd
import numpy as np

# 1. Page Configuration & Custom Premium UI Styling
st.set_page_config(page_title="AI Churn Analytics", page_icon="⚡", layout="centered")

# Custom Glassmorphism CSS for UI Enhancement
st.markdown("""
    <style>
    /* Main App Background */
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
        color: #f8fafc;
    }
    /* Main Title Styling */
    .main-title {
        font-family: 'Inter', sans-serif;
        font-weight: 800;
        font-size: 2.8rem;
        background: linear-gradient(90deg, #38bdf8, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 5px;
    }
    .subtitle {
        text-align: center;
        color: #94a3b8;
        font-size: 1.1rem;
        margin-bottom: 35px;
    }
    /* Section Cards Styling */
    .card-box {
        background: rgba(30, 41, 59, 0.7);
        padding: 25px;
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.05);
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.2);
        margin-bottom: 20px;
    }
    /* Custom Button Style */
    .stButton>button {
        background: linear-gradient(90deg, #6366f1, #4f46e5) !important;
        color: white !important;
        font-weight: 600 !important;
        padding: 12px 24px !important;
        border-radius: 10px !important;
        border: none !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.4) !important;
    }
    .stButton>button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(99, 102, 241, 0.6) !important;
    }
    </style>
""", unsafe_allow_html=True)

# Top Header Banner
st.markdown('<h1 class="main-title">⚡ AI Churn Analytics Dashboard</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Predict customer retention risks instantly using optimized LightGBM model</p>', unsafe_allow_html=True)

# 2. Model & Columns Loading
@st.cache_resource
def load_model():
    with open('churn_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('model_columns.pkl', 'rb') as f:
        model_columns = pickle.load(f)
    return model, model_columns

try:
    model, model_columns = load_model()
except FileNotFoundError:
    st.error("❌ `churn_model.pkl` ya `model_columns.pkl` file nahi mili. Pehle model save karein.")
    st.stop()

# 3. Form Layout wrapped in custom card div
st.markdown('<div class="card-box">', unsafe_allow_html=True)
st.subheader("📋 Customer Account Profile")

col1, col2 = st.columns(2)

with col1:
    tenure = st.slider("Customer Tenure (Months)", min_value=0, max_value=72, value=12, help="Company ke sath total mahine")
    monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=65.0, step=0.5)
    total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=750.0, step=10.0)

with col2:
    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    internet_service = st.selectbox("Internet Service Provider", ["Fiber optic", "DSL", "No"])
st.markdown('</div>', unsafe_allow_html=True)

# 4. Processing Inputs
input_data = pd.DataFrame([{
    'tenure': tenure,
    'MonthlyCharges': monthly_charges,
    'TotalCharges': total_charges,
    'Contract': contract,
    'InternetService': internet_service
}])

# Matching columns with standard One-Hot encoding schema
input_encoded = pd.get_dummies(input_data)
input_final = input_encoded.reindex(columns=model_columns, fill_value=0)

# 5. Prediction Action
if st.button("Analyze Risk Metrics 🚀", use_container_width=True):
    prediction_prob = model.predict(input_final)[0]
    prob_percentage = prediction_prob * 100
    
    st.markdown('<div class="card-box">', unsafe_allow_html=True)
    st.subheader("📊 Diagnostic Report")
    
    # Custom Modern Metric Display
    col_m1, col_m2 = st.columns([1, 2])
    
    with col_m1:
        if prediction_prob >= 0.5:
            st.metric(label="Risk Status", value="HIGH RISK", delta="-Danger", delta_color="inverse")
        else:
            st.metric(label="Risk Status", value="LOYAL", delta="+Safe", delta_color="normal")
            
    with col_m2:
        st.write(f"**Churn Probability Rate:** `{prob_percentage:.1f}%`")
        if prediction_prob >= 0.5:
            st.progress(prediction_prob, text="Critical Retention Risk Alert")
        else:
            st.progress(prediction_prob, text="Stable Customer Health")

    st.markdown("---")
    
    # Business Advisory Box
    if prediction_prob >= 0.5:
        st.markdown(f"""
        🚨 **Operational Alert:** Yeh customer company chor kar ja sakta hai (**{prob_percentage:.1f}%** probability). 
        
        **Recommended Strategy:**
        * Unhain **Fiber Optic** ya **Month-to-month contract** se hata kar discount par 1-year contract offer karein.
        * Special retention retention agent ki call schedule karein.
        """)
    else:
        st.markdown(f"""
        ✨ **Account Status Clean:** Customer filhal satisfy lag raha hai (**{prob_percentage:.1f}%** churn risk). 
        
        **Recommended Action:**
        * Koi fori action zaroori nahi. Naye features ke newsletter send karte rahein.
        """)
    st.markdown('</div>', unsafe_allow_html=True)