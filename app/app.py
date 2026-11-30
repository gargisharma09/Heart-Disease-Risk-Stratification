import os
import sys
import json
import joblib
import tempfile
from datetime import datetime
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import shap
from fpdf import FPDF

# Set page layout & title
st.set_page_config(
    page_title="Heart Disease Risk Stratification | Clinical Decision Support Suite",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Paths configuration
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(CURRENT_DIR) if os.path.basename(CURRENT_DIR) == 'app' else CURRENT_DIR
MODELS_DIR = os.path.join(BASE_DIR, 'models')
REPORTS_DIR = os.path.join(BASE_DIR, 'reports')
FIGURES_DIR = os.path.join(REPORTS_DIR, 'figures')
DATA_DIR = os.path.join(BASE_DIR, 'data')

# Custom CSS Styling (Slate-Navy / Cool Cyan-Indigo theme)
st.markdown("""
<style>
    .main {
        background-color: #090d16;
        color: #f1f5f9;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
    }
    .header-banner {
        background: linear-gradient(135deg, #0b1329 0%, #131c38 50%, #1e2246 100%);
        padding: 1.5rem 1.8rem;
        border-radius: 14px;
        border: 1px solid rgba(99, 102, 241, 0.25);
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.35);
    }
    .header-title {
        color: #f8fafc;
        font-size: 1.85rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .header-subtitle {
        color: #38bdf8;
        font-size: 0.95rem;
        margin-top: 0.3rem;
        font-weight: 500;
    }
    .risk-badge-low {
        background-color: rgba(16, 185, 129, 0.15);
        color: #34d399;
        border: 1px solid #10b981;
        padding: 0.6rem 1.2rem;
        border-radius: 10px;
        font-weight: 700;
        font-size: 1.15rem;
        display: inline-block;
    }
    .risk-badge-medium {
        background-color: rgba(245, 158, 11, 0.15);
        color: #fbbf24;
        border: 1px solid #f59e0b;
        padding: 0.6rem 1.2rem;
        border-radius: 10px;
        font-weight: 700;
        font-size: 1.15rem;
        display: inline-block;
    }
    .risk-badge-high {
        background-color: rgba(239, 68, 68, 0.15);
        color: #f87171;
        border: 1px solid #ef4444;
        padding: 0.6rem 1.2rem;
        border-radius: 10px;
        font-weight: 700;
        font-size: 1.15rem;
        display: inline-block;
    }
    .section-title {
        color: #38bdf8;
        font-size: 1.05rem;
        font-weight: 600;
        margin-bottom: 0.6rem;
        border-bottom: 1px solid #1e293b;
        padding-bottom: 0.3rem;
    }
</style>
""", unsafe_allow_html=True)

FEATURE_COLS = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
    'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'
]

FEATURE_LABELS = {
    'age': 'Age (years)',
    'sex': 'Sex',
    'cp': 'Chest Pain Type (cp)',
    'trestbps': 'Resting Blood Pressure (mmHg)',
    'chol': 'Serum Cholesterol (mg/dL)',
    'fbs': 'Fasting Blood Sugar > 120 mg/dL',
    'restecg': 'Resting ECG',
    'thalach': 'Max Heart Rate (thalach)',
    'exang': 'Exercise Induced Angina',
    'oldpeak': 'ST Depression (oldpeak)',
    'slope': 'Peak ST Slope',
    'ca': 'Major Vessels Colored (ca)',
    'thal': 'Thallium Scintigraphy (thal)'
}

# Verified real patient rows from data/heart.csv
# Row 225: target=0, probability=0.075 (7.5%)
SAMPLE_LOW_RISK = {
    'age': 34, 'sex': 0, 'cp': 2, 'trestbps': 118, 'chol': 210, 'fbs': 0,
    'restecg': 0, 'thalach': 192, 'exang': 0, 'oldpeak': 0.7, 'slope': 1,
    'ca': 0, 'thal': 3
}

# Row 206: target=1, probability=0.934 (93.4%)
SAMPLE_HIGH_RISK = {
    'age': 58, 'sex': 1, 'cp': 4, 'trestbps': 128, 'chol': 259, 'fbs': 0,
    'restecg': 2, 'thalach': 130, 'exang': 1, 'oldpeak': 3.0, 'slope': 2,
    'ca': 2, 'thal': 7
}

@st.cache_resource
def load_all_artifacts():
    models = {}
    metrics = {}
    error_msg = None
    
    # 1. Load models/all_models.pkl
    all_models_path = os.path.join(MODELS_DIR, 'all_models.pkl')
    if os.path.exists(all_models_path):
        try:
            models = joblib.load(all_models_path)
        except Exception as e:
            error_msg = f"Failed to load models/all_models.pkl: {e}"
    else:
        # Fallback to stacking.pkl if all_models.pkl not yet generated
        stacking_path = os.path.join(MODELS_DIR, 'stacking.pkl')
        if os.path.exists(stacking_path):
            try:
                models['Stacking Classifier'] = joblib.load(stacking_path)
            except Exception as e:
                error_msg = f"Failed to load fallback stacking.pkl: {e}"
        else:
            error_msg = "Model artifacts not found in models/ directory."
            
    # 2. Load reports/metrics.json
    metrics_path = os.path.join(REPORTS_DIR, 'metrics.json')
    if os.path.exists(metrics_path):
        try:
            with open(metrics_path, 'r', encoding='utf-8') as f:
                metrics = json.load(f)
        except Exception as e:
            error_msg = f"Failed to load reports/metrics.json: {e}"
            
    return models, metrics, error_msg

models_dict, report_metrics, load_error = load_all_artifacts()

# PDF Generator Function
def format_pdf_feature_val(col, val):
    if col == 'sex':
        return 'Male' if int(val) == 1 else 'Female'
    elif col == 'cp':
        return {1: '1: Typ Angina', 2: '2: Atyp Angina', 3: '3: Non-Anginal', 4: '4: Asymptomatic'}.get(int(val), str(val))
    elif col == 'fbs':
        return 'Yes (>120)' if int(val) == 1 else 'No (<=120)'
    elif col == 'restecg':
        return {0: '0: Normal', 1: '1: ST-T Abn', 2: '2: LVH'}.get(int(val), str(val))
    elif col == 'exang':
        return 'Yes (1)' if int(val) == 1 else 'No (0)'
    elif col == 'slope':
        return {1: '1: Up', 2: '2: Flat', 3: '3: Down'}.get(int(val), str(val))
    elif col == 'ca':
        return f"{int(val)} vessels"
    elif col == 'thal':
        return {3: '3: Normal', 6: '6: Fixed', 7: '7: Reversible'}.get(int(val), str(val))
    elif col == 'oldpeak':
        return f"{float(val):.1f} mm"
    else:
        return f"{int(val) if float(val).is_integer() else float(val):.0f}"

def generate_pdf_bytes(patient_dict, risk_level, risk_prob, model_comparison, shap_img_path=None):
    pdf = FPDF(orientation='P', unit='mm', format='A4')
    pdf.set_auto_page_break(auto=False)
    pdf.add_page()
    pdf.set_margins(10, 10, 10)
    pdf.set_y(10)
    
    # Title
    pdf.set_font('Helvetica', 'B', 15)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 7, 'CardioStrat: Heart Disease Risk Assessment Report', new_x='LMARGIN', new_y='NEXT', align='C')
    
    # Date and Time
    pdf.set_font('Helvetica', '', 9)
    pdf.set_text_color(100, 116, 139)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    pdf.cell(0, 5, f'Evaluation Date & Time: {now_str}', new_x='LMARGIN', new_y='NEXT', align='C')
    pdf.ln(2)
    
    # Risk Level and Probability Banner
    prob_pct = risk_prob * 100.0 if risk_prob <= 1.0 else risk_prob
    if prob_pct >= 65:
        banner_fill = (254, 226, 226)
        banner_text = (185, 28, 28)
    elif prob_pct >= 35:
        banner_fill = (254, 243, 199)
        banner_text = (180, 83, 9)
    else:
        banner_fill = (209, 250, 229)
        banner_text = (4, 120, 87)
        
    pdf.set_fill_color(*banner_fill)
    pdf.set_text_color(*banner_text)
    pdf.set_font('Helvetica', 'B', 12)
    pdf.cell(0, 8, f'Stratified Risk Status: {risk_level.upper()} (Risk Probability: {prob_pct:.1f}%)', border=1, fill=True, new_x='LMARGIN', new_y='NEXT', align='C')
    pdf.ln(3)
    
    # Input Summary Table
    pdf.set_text_color(15, 23, 42)
    pdf.set_font('Helvetica', 'B', 10)
    pdf.cell(0, 5, 'Patient Input Summary', new_x='LMARGIN', new_y='NEXT')
    
    items = list(patient_dict.items())
    half = (len(items) + 1) // 2
    col1_items = items[:half]
    col2_items = items[half:]
    
    pdf.set_font('Helvetica', '', 8)
    pdf.set_fill_color(248, 250, 252)
    
    for i in range(half):
        k1, v1 = col1_items[i]
        lbl1 = FEATURE_LABELS.get(k1, k1)
        fmt1 = format_pdf_feature_val(k1, v1)
        
        pdf.set_font('Helvetica', 'B', 8)
        pdf.cell(32, 4.5, f" {lbl1}", border=1, fill=True)
        pdf.set_font('Helvetica', '', 8)
        pdf.cell(63, 4.5, f" {fmt1}", border=1)
        
        if i < len(col2_items):
            k2, v2 = col2_items[i]
            lbl2 = FEATURE_LABELS.get(k2, k2)
            fmt2 = format_pdf_feature_val(k2, v2)
            pdf.set_font('Helvetica', 'B', 8)
            pdf.cell(32, 4.5, f" {lbl2}", border=1, fill=True)
            pdf.set_font('Helvetica', '', 8)
            pdf.cell(63, 4.5, f" {fmt2}", border=1, new_x='LMARGIN', new_y='NEXT')
        else:
            pdf.cell(95, 4.5, "", border=1, new_x='LMARGIN', new_y='NEXT')
            
    pdf.ln(3)
    
    # Model Comparison Values
    pdf.set_font('Helvetica', 'B', 10)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 5, 'Multi-Model Comparison (Class 1 Risk Probability)', new_x='LMARGIN', new_y='NEXT')
    
    num_models = len(model_comparison)
    cell_w = 190.0 / max(num_models, 1)
    
    pdf.set_font('Helvetica', 'B', 7.5)
    for m_name in model_comparison.keys():
        fill = 'Stacking' in m_name
        pdf.set_fill_color(224, 231, 255) if fill else pdf.set_fill_color(241, 245, 249)
        pdf.cell(cell_w, 5, m_name, border=1, fill=True, align='C')
    pdf.ln(5)
    
    pdf.set_font('Helvetica', '', 8.5)
    for m_name, m_prob in model_comparison.items():
        fill = 'Stacking' in m_name
        p_val = m_prob * 100.0 if m_prob <= 1.0 else m_prob
        pdf.set_fill_color(238, 242, 255) if fill else pdf.set_fill_color(255, 255, 255)
        pdf.set_font('Helvetica', 'B' if fill else '', 8.5)
        pdf.cell(cell_w, 5, f"{p_val:.1f}%", border=1, fill=True, align='C')
    pdf.ln(7)
    
    # SHAP Waterfall Image
    pdf.set_font('Helvetica', 'B', 10)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 5, 'Local SHAP Feature Attribution (Waterfall Plot)', new_x='LMARGIN', new_y='NEXT')
    
    if shap_img_path and os.path.exists(shap_img_path):
        curr_y = pdf.get_y() + 1
        pdf.image(shap_img_path, x=15, y=curr_y, w=180, h=92)
        pdf.set_y(curr_y + 94)
    else:
        pdf.set_font('Helvetica', 'I', 8)
        pdf.cell(0, 15, '[SHAP waterfall visualization not available for this run]', border=1, align='C', new_x='LMARGIN', new_y='NEXT')
        pdf.ln(5)
        
    # Required Medical Disclaimer Line
    pdf.set_y(282)
    pdf.set_font('Helvetica', 'B', 8.5)
    pdf.set_text_color(100, 116, 139)
    pdf.cell(0, 5, 'Decision-support tool, not a medical diagnosis.', new_x='LMARGIN', new_y='NEXT', align='C')
    
    return bytes(pdf.output())

# Sidebar Setup
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/heart-health.png", width=70)
    st.title("CardioStrat")
    
    # Navigation Page Selector
    nav_page = st.radio(
        "📍 Navigation",
        ["🧠 Predict Patient Risk", "📊 Model Performance", "🏠 Executive Overview"],
        index=0
    )
    
    st.divider()
    primary_model_key = 'Stacking Classifier' if 'Stacking Classifier' in models_dict else (
        list(models_dict.keys())[0] if models_dict else 'Stacking'
    )
    st.markdown("### 🎯 Primary Model")
    st.info(f"**{primary_model_key}** (Meta-Learner)")
    st.caption("Heart Disease Risk Stratification Engine v2.6")

# Header Banner
st.markdown("""
<div class="header-banner">
    <div class="header-title">🫀 Heart Disease Risk Stratification Engine</div>
    <div class="header-subtitle">Clinical Decision Support Suite | Calibrated Multi-Model Ensembles & SHAP Explainability</div>
</div>
""", unsafe_allow_html=True)

if load_error:
    st.error(f"⚠️ {load_error}")

# ===================================================================================
# PAGE 1: PREDICT PATIENT RISK
# ===================================================================================
if nav_page == "🧠 Predict Patient Risk":
    st.subheader("🩺 Patient Risk Stratification")
    
    # ITEM 1: Two buttons above the form with preset sample patients
    col_preset1, col_preset2 = st.columns(2)
    with col_preset1:
        if st.button("🟢 Load sample LOW-risk patient", use_container_width=True):
            for k, v in SAMPLE_LOW_RISK.items():
                st.session_state[f"inp_{k}"] = v
            st.session_state["preset_note"] = "Loaded Low-Risk sample (Patient #225 from data/heart.csv: True label=0, Model prob=7.5%)"
            st.rerun()

    with col_preset2:
        if st.button("🔴 Load sample HIGH-risk patient", use_container_width=True):
            for k, v in SAMPLE_HIGH_RISK.items():
                st.session_state[f"inp_{k}"] = v
            st.session_state["preset_note"] = "Loaded High-Risk sample (Patient #206 from data/heart.csv: True label=1, Model prob=93.4%)"
            st.rerun()

    # Small note saying they are real examples from dataset
    st.caption("ℹ️ *Note: These buttons load real, verified patient examples from `data/heart.csv` (Row 225 for Low-Risk, Row 206 for High-Risk).*")
    if "preset_note" in st.session_state:
        st.success(st.session_state["preset_note"])

    # Patient diagnostic input form
    with st.form("patient_data_form"):
        col_a, col_b, col_c = st.columns(3)
        
        with col_a:
            st.markdown('<div class="section-title">👤 Demographics & Vitals</div>', unsafe_allow_html=True)
            age = st.number_input("Age (Years)", 20, 100, int(st.session_state.get("inp_age", 55)))
            sex = st.selectbox(
                "Biological Sex", options=[0, 1],
                format_func=lambda x: "Female (0)" if x == 0 else "Male (1)",
                index=[0, 1].index(int(st.session_state.get("inp_sex", 1)))
            )
            trestbps = st.number_input("Resting Blood Pressure (mmHg)", 80, 220, int(st.session_state.get("inp_trestbps", 130)))
            chol = st.number_input("Serum Cholesterol (mg/dL)", 100, 580, int(st.session_state.get("inp_chol", 240)))
            fbs = st.selectbox(
                "Fasting Blood Sugar > 120 mg/dL", options=[0, 1],
                format_func=lambda x: "No / <= 120 (0)" if x == 0 else "Yes / > 120 (1)",
                index=[0, 1].index(int(st.session_state.get("inp_fbs", 0)))
            )
            
        with col_b:
            st.markdown('<div class="section-title">🫀 Symptoms & Resting ECG</div>', unsafe_allow_html=True)
            cp = st.selectbox(
                "Chest Pain Type (cp)", options=[1, 2, 3, 4],
                format_func=lambda x: {
                    1: "1: Typical Angina", 2: "2: Atypical Angina",
                    3: "3: Non-Anginal Pain", 4: "4: Asymptomatic"
                }[x],
                index=[1, 2, 3, 4].index(int(st.session_state.get("inp_cp", 1)))
            )
            restecg = st.selectbox(
                "Resting ECG (restecg)", options=[0, 1, 2],
                format_func=lambda x: {
                    0: "0: Normal", 1: "1: ST-T Abnormality", 2: "2: LV Hypertrophy"
                }[x],
                index=[0, 1, 2].index(int(st.session_state.get("inp_restecg", 0)))
            )
            thalach = st.number_input("Max Heart Rate Achieved (bpm)", 60, 220, int(st.session_state.get("inp_thalach", 150)))
            exang = st.selectbox(
                "Exercise Induced Angina (exang)", options=[0, 1],
                format_func=lambda x: "No (0)" if x == 0 else "Yes (1)",
                index=[0, 1].index(int(st.session_state.get("inp_exang", 0)))
            )
            
        with col_c:
            st.markdown('<div class="section-title">📉 Stress Test & Fluoroscopy</div>', unsafe_allow_html=True)
            oldpeak = st.number_input(
                "ST Depression (oldpeak, mm)", 0.0, 8.0,
                float(st.session_state.get("inp_oldpeak", 1.0)), step=0.1
            )
            slope = st.selectbox(
                "Peak Exercise ST Slope", options=[1, 2, 3],
                format_func=lambda x: {1: "1: Upsloping", 2: "2: Flat", 3: "3: Downsloping"}[x],
                index=[1, 2, 3].index(int(st.session_state.get("inp_slope", 1)))
            )
            ca = st.selectbox(
                "Fluoroscopy Major Vessels (ca, 0-3)", options=[0.0, 1.0, 2.0, 3.0],
                format_func=lambda x: f"{int(x)} Major Vessel(s)",
                index=[0.0, 1.0, 2.0, 3.0].index(float(st.session_state.get("inp_ca", 0.0)))
            )
            thal = st.selectbox(
                "Thallium Scintigraphy (thal)", options=[3.0, 6.0, 7.0],
                format_func=lambda x: {3.0: "3: Normal", 6.0: "6: Fixed Defect", 7.0: "7: Reversible Defect"}[x],
                index=[3.0, 6.0, 7.0].index(float(st.session_state.get("inp_thal", 3.0)))
            )

        submit_btn = st.form_submit_button("⚡ Run Stratification & Explain", type="primary", use_container_width=True)

    # Input dataframe
    patient_dict = {
        'age': age, 'sex': sex, 'cp': cp, 'trestbps': trestbps, 'chol': chol, 'fbs': fbs,
        'restecg': restecg, 'thalach': thalach, 'exang': exang, 'oldpeak': oldpeak,
        'slope': slope, 'ca': ca, 'thal': thal
    }
    patient_df = pd.DataFrame([patient_dict], columns=FEATURE_COLS)

    if submit_btn or 'last_patient_df' in st.session_state:
        if submit_btn:
            st.session_state['last_patient_df'] = patient_df
        else:
            patient_df = st.session_state['last_patient_df']

        st.write("---")
        st.subheader("📊 Diagnostic Stratification Result")
        
        try:
            # 1. Primary Model Prediction (Stacking Classifier)
            stack_model = models_dict.get('Stacking Classifier', list(models_dict.values())[0])
            risk_prob = float(stack_model.predict_proba(patient_df)[0, 1])
            risk_pct = risk_prob * 100.0
            
            res_col1, res_col2 = st.columns([1, 1.2])
            
            with res_col1:
                st.markdown("#### Patient Risk Category")
                if risk_pct < 35.0:
                    risk_level_str = "Low Risk"
                    st.markdown(f'<div class="risk-badge-low">🟢 LOW RISK ({risk_pct:.1f}%)</div>', unsafe_allow_html=True)
                    st.success("✅ **Clinical Guidance**: Low probability of hemodynamically significant coronary disease. Recommend routine health checkups and healthy lifestyle.")
                elif risk_pct < 65.0:
                    risk_level_str = "Moderate Risk"
                    st.markdown(f'<div class="risk-badge-medium">🟡 MODERATE RISK ({risk_pct:.1f}%)</div>', unsafe_allow_html=True)
                    st.warning("⚠️ **Clinical Guidance**: Intermediate clinical risk. Recommend follow-up stress echocardiography and lipid profile monitoring.")
                else:
                    risk_level_str = "High Risk"
                    st.markdown(f'<div class="risk-badge-high">🔴 HIGH RISK ({risk_pct:.1f}%)</div>', unsafe_allow_html=True)
                    st.error("🚨 **Clinical Guidance**: High probability of obstructive coronary disease. Cardiology consultation and diagnostic angiography indicated.")

            with res_col2:
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=risk_pct,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Stacking Classifier Probability", 'font': {'size': 16, 'color': '#ffffff'}},
                    number={'suffix': "%", 'font': {'size': 32, 'color': '#38bdf8'}},
                    gauge={
                        'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#ffffff"},
                        'bar': {'color': "#6366f1"},
                        'bgcolor': "#1e293b",
                        'borderwidth': 1,
                        'bordercolor': "#334155",
                        'steps': [
                            {'range': [0, 35], 'color': 'rgba(16, 185, 129, 0.25)'},
                            {'range': [35, 65], 'color': 'rgba(245, 158, 11, 0.25)'},
                            {'range': [65, 100], 'color': 'rgba(239, 68, 68, 0.25)'}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': risk_pct
                        }
                    }
                ))
                fig_gauge.update_layout(height=250, margin=dict(l=20, r=20, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_gauge, use_container_width=True)

            # ITEM 2: Model comparison bar chart showing predict_proba (class 1) from each of the 5 models in all_models.pkl
            st.write("---")
            st.subheader("📊 Model Comparison")
            st.write("Cross-architecture risk probability comparison across all 5 models in `all_models.pkl`, with the **Stacked Super Ensemble highlighted**:")
            
            comparison_probs = {}
            for m_name, m_model in models_dict.items():
                try:
                    prob_val = float(m_model.predict_proba(patient_df)[0, 1]) * 100.0
                    comparison_probs[m_name] = prob_val
                except Exception as ex:
                    st.warning(f"Could not compute prediction for {m_name}: {ex}")

            # Plot model comparison bar chart
            m_names = list(comparison_probs.keys())
            m_vals = list(comparison_probs.values())
            
            # Highlight stacked model in indigo/purple, base models in cyan
            m_colors = ['#6366f1' if 'Stacking' in name else '#06b6d4' for name in m_names]
            
            fig_bar_comp = go.Figure(go.Bar(
                x=m_names,
                y=m_vals,
                marker=dict(
                    color=m_colors,
                    line=dict(width=1.5, color=['#ffffff' if 'Stacking' in name else '#334155' for name in m_names])
                ),
                text=[f"{v:.1f}%" for v in m_vals],
                textposition='outside'
            ))
            fig_bar_comp.update_layout(
                yaxis=dict(range=[0, 108], title="Risk Probability (%)"),
                xaxis=dict(title="Model Architecture"),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#f1f5f9"),
                height=340,
                margin=dict(l=20, r=20, t=20, b=20)
            )
            st.plotly_chart(fig_bar_comp, use_container_width=True)

            # ITEM 4 & Local SHAP Waterfall
            st.write("---")
            st.subheader("🔬 Local SHAP Explainability & Waterfall Breakdown")
            
            temp_shap_path = os.path.join(tempfile.gettempdir(), 'current_patient_shap_waterfall.png')
            
            try:
                # Compute SHAP explanation on the Stacking Classifier pipeline
                preproc = stack_model.named_steps['preprocessor']
                clf = stack_model.named_steps['classifier']
                
                # Background data from train set or current input
                train_data_path = os.path.join(DATA_DIR, 'X_train_raw.csv')
                if os.path.exists(train_data_path):
                    X_bg = pd.read_csv(train_data_path)[FEATURE_COLS]
                else:
                    X_bg = patient_df
                    
                X_bg_trans = preproc.transform(X_bg)
                bg_summary = shap.kmeans(X_bg_trans, min(15, len(X_bg_trans)))
                explainer = shap.KernelExplainer(lambda x: clf.predict_proba(x)[:, 1], bg_summary)
                
                patient_trans = preproc.transform(patient_df)
                raw_shap = explainer.shap_values(patient_trans, nsamples=40, silent=True)
                
                if isinstance(raw_shap, list):
                    shap_vec = raw_shap[1][0] if len(raw_shap) > 1 else raw_shap[0][0]
                else:
                    shap_vec = raw_shap[0]
                    
                # Create and save waterfall figure
                fig_shap, ax = plt.subplots(figsize=(8, 4.2))
                bar_cols = ['#f43f5e' if v >= 0 else '#06b6d4' for v in shap_vec]
                y_positions = np.arange(len(FEATURE_COLS))
                
                # Pair with unscaled patient values for readability
                feature_display_labels = [
                    f"{FEATURE_LABELS.get(col, col)} = {format_pdf_feature_val(col, patient_dict[col])}"
                    for col in FEATURE_COLS
                ]
                
                ax.barh(y_positions, shap_vec, color=bar_cols, align='center')
                ax.set_yticks(y_positions)
                ax.set_yticklabels(feature_display_labels, fontsize=8)
                ax.invert_yaxis()
                ax.set_xlabel("SHAP Impact on Predicted Probability", fontsize=9)
                ax.set_title("Local Feature Contribution (Red = Elevates Risk, Cyan = Lowers Risk)", fontsize=10, fontweight='bold')
                plt.tight_layout()
                fig_shap.savefig(temp_shap_path, dpi=150)
                st.pyplot(fig_shap)
                plt.close(fig_shap)
                
            except Exception as e:
                st.warning(f"Could not render dynamic SHAP waterfall: {e}")
                temp_shap_path = None

            # ITEM 4: Download report (PDF) button
            st.write("---")
            st.markdown("#### 📄 Clinical Diagnostic PDF Consultation Report")
            
            try:
                pdf_bytes = generate_pdf_bytes(
                    patient_dict=patient_dict,
                    risk_level=risk_level_str,
                    risk_prob=risk_prob,
                    model_comparison=comparison_probs,
                    shap_img_path=temp_shap_path
                )
                
                st.download_button(
                    label="📥 Download report (PDF)",
                    data=pdf_bytes,
                    file_name=f"cardiac_risk_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                    mime="application/pdf",
                    use_container_width=True
                )
                st.caption("ℹ️ *Generates a verified, one-page clinical report with input summary, risk score, multi-model comparison, and SHAP explanation.*")
            except Exception as e:
                st.error(f"Error generating PDF report: {e}")

        except Exception as ex:
            st.error(f"Prediction execution error: {ex}")

# ===================================================================================
# PAGE 2: 📊 MODEL PERFORMANCE (NEW NAVIGATION PAGE REQUIRED IN ITEM 3)
# ===================================================================================
elif nav_page == "📊 Model Performance":
    st.subheader("📊 Model Performance & Benchmarks")
    
    # Show test set size and note that the dataset is small (303 patients)
    test_size = report_metrics.get('test_set_size', 61)
    train_size = report_metrics.get('train_set_size', 242)
    total_size = report_metrics.get('total_patients', 303)
    
    st.markdown(f"**Test Set Size**: `{test_size} patients` (Hold-out test cohort, 20% stratified split)")
    st.markdown(f"**Training Set Size**: `{train_size} patients` | **Total Dataset**: `{total_size} patients`")
    
    st.info("ℹ️ **Clinical Methodology Note**: The dataset is small (**303 total patients** from the UCI Cleveland Heart Disease cohort). Therefore, 5-fold stratified cross-validation and regularized meta-ensembling (Stacking) are strictly enforced to avoid overfitting and ensure reliable risk estimates.")
    
    # 1. Test-Metrics Table
    st.markdown("### 🏆 Held-Out Test Cohort Evaluation Metrics")
    test_metrics_data = report_metrics.get('test_metrics', {})
    if test_metrics_data:
        df_test_metrics = pd.DataFrame(test_metrics_data).T
        st.dataframe(
            df_test_metrics.style.highlight_max(axis=0, color='rgba(99, 102, 241, 0.35)').format('{:.3f}'),
            use_container_width=True
        )
    else:
        st.warning("Test metrics data not found in `reports/metrics.json`.")

    # 2. Cross-Validation Mean ± Std Table
    st.markdown("### 🔄 5-Fold Stratified Cross-Validation (Mean ± Std)")
    cv_metrics_data = report_metrics.get('cv_metrics_mean_std', {})
    if cv_metrics_data:
        df_cv_metrics = pd.DataFrame(cv_metrics_data).T
        st.dataframe(df_cv_metrics, use_container_width=True)
    else:
        st.warning("Cross-validation metrics not found in `reports/metrics.json`.")

    st.write("---")
    st.markdown("### 🖼️ Diagnostic Performance Figures & Visualizations")
    
    # 3. fig11_confusion_matrices.png
    fig11_path = os.path.join(FIGURES_DIR, 'fig11_confusion_matrices.png')
    st.markdown("#### Figure 11: Confusion Matrices (All 5 Models on Held-out Test Set)")
    if os.path.exists(fig11_path):
        st.image(fig11_path, caption="Figure 11: Confusion matrices showing True Negatives, False Positives, False Negatives, and True Positives across all 5 architectures.", use_container_width=True)
    else:
        st.warning(f"File not found: {fig11_path}")

    # 4. fig12_roc_curves.png
    fig12_path = os.path.join(FIGURES_DIR, 'fig12_roc_curves.png')
    st.markdown("#### Figure 12: Receiver Operating Characteristic (ROC) Curves")
    if os.path.exists(fig12_path):
        st.image(fig12_path, caption="Figure 12: Receiver Operating Characteristic (ROC) curves with corresponding AUC values for all base learners and the Stacking meta-classifier.", use_container_width=True)
    else:
        st.warning(f"File not found: {fig12_path}")

    # 5. fig13_shap_global_bar.png
    fig13_path = os.path.join(FIGURES_DIR, 'fig13_shap_global_bar.png')
    st.markdown("#### Figure 13: Global SHAP Feature Importance")
    if os.path.exists(fig13_path):
        st.image(fig13_path, caption="Figure 13: Global mean absolute SHAP values ranking the diagnostic influence of all 13 clinical factors on the Stacking Classifier.", use_container_width=True)
    else:
        st.warning(f"File not found: {fig13_path}")

# ===================================================================================
# PAGE 3: 🏠 EXECUTIVE OVERVIEW & CLINICAL SPECS
# ===================================================================================
elif nav_page == "🏠 Executive Overview":
    st.subheader("📌 System Architecture & Verified Clinical Protocol")
    
    st.markdown("""
    ### 🔬 System Architecture Summary
    - **Dataset**: UCI Cleveland Heart Disease dataset (303 patient records, 13 features + binary target).
    - **Preprocessing**: Imputation and scaling strictly fitted on training splits to prevent data leakage. Outliers are retained without artificial capping as physiological extremes are clinically valid.
    - **Models**:
      1. **Logistic Regression**: Linear baseline with regularized log-odds.
      2. **Random Forest Classifier**: Ensemble bagging of decision trees.
      3. **Gradient Boosting Classifier**: Sequential gradient-boosted trees.
      4. **XGBoost Classifier**: Extreme gradient boosting with regularized depth control.
      5. **Stacking Classifier (Meta-Learner)**: Combines probabilities of all 4 base models using Logistic Regression.
    - **Explainability**: SHAP (SHapley Additive exPlanations) provides both global population rankings and local patient-level waterfall force plots.
    """)
    
    st.markdown("### 📋 13 Clinical Feature Schema & Normal Ranges")
    st.dataframe(pd.DataFrame([
        {'Feature': 'age', 'Description': 'Patient Age in completed years', 'Normal Range / Categories': '20 - 100 years'},
        {'Feature': 'sex', 'Description': 'Biological Sex', 'Normal Range / Categories': '0 = Female, 1 = Male'},
        {'Feature': 'cp', 'Description': 'Chest Pain Type', 'Normal Range / Categories': '1 = Typical, 2 = Atypical, 3 = Non-anginal, 4 = Asymptomatic'},
        {'Feature': 'trestbps', 'Description': 'Resting Blood Pressure on admission', 'Normal Range / Categories': '80 - 220 mmHg (Normal < 120)'},
        {'Feature': 'chol', 'Description': 'Serum Total Cholesterol', 'Normal Range / Categories': '100 - 580 mg/dL (Desirable < 200)'},
        {'Feature': 'fbs', 'Description': 'Fasting Blood Sugar > 120 mg/dL', 'Normal Range / Categories': '0 = <= 120 mg/dL, 1 = > 120 mg/dL'},
        {'Feature': 'restecg', 'Description': 'Resting Electrocardiographic Results', 'Normal Range / Categories': '0 = Normal, 1 = ST-T Abnormality, 2 = LV Hypertrophy'},
        {'Feature': 'thalach', 'Description': 'Maximum Heart Rate Achieved', 'Normal Range / Categories': '60 - 220 bpm'},
        {'Feature': 'exang', 'Description': 'Exercise Induced Angina', 'Normal Range / Categories': '0 = No, 1 = Yes'},
        {'Feature': 'oldpeak', 'Description': 'ST Depression Induced by Exercise', 'Normal Range / Categories': '0.0 - 8.0 mm'},
        {'Feature': 'slope', 'Description': 'Slope of Peak Exercise ST Segment', 'Normal Range / Categories': '1 = Upsloping, 2 = Flat, 3 = Downsloping'},
        {'Feature': 'ca', 'Description': 'Major Vessels Colored by Fluoroscopy', 'Normal Range / Categories': '0 - 3 vessels'},
        {'Feature': 'thal', 'Description': 'Thallium Nuclear Perfusion Scintigraphy', 'Normal Range / Categories': '3 = Normal, 6 = Fixed Defect, 7 = Reversible Defect'}
    ]), use_container_width=True, hide_index=True)
