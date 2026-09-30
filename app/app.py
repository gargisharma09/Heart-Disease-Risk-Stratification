import os
import json
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import shap

# Set page layout & title
st.set_page_config(
    page_title="Heart Disease Risk Stratification | Advanced AI Clinical Suite",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Base Path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
DATA_DIR = os.path.join(BASE_DIR, 'data')

# Custom Modern CSS Styling
st.markdown("""
<style>
    /* Global Styles */
    .main {
        background-color: #0f172a;
        color: #f8fafc;
        font-family: 'Inter', system-ui, -apple-system, sans-serif;
    }
    
    /* Header Gradient Banner */
    .header-banner {
        background: linear-gradient(135deg, #1e1b4b 0%, #312e81 40%, #4338ca 100%);
        padding: 1.8rem 2rem;
        border-radius: 16px;
        box-shadow: 0 10px 25px -5px rgba(67, 56, 202, 0.4);
        margin-bottom: 2rem;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    .header-title {
        color: #ffffff;
        font-size: 2.2rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.02em;
    }
    
    .header-subtitle {
        color: #c7d2fe;
        font-size: 1.05rem;
        margin-top: 0.4rem;
        font-weight: 400;
    }
    
    /* Metric Cards */
    .metric-card {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
        transition: transform 0.2s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        border-color: #6366f1;
    }
    
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #38bdf8;
    }
    
    .metric-label {
        font-size: 0.85rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-top: 0.3rem;
    }
    
    /* Risk Badges */
    .risk-badge-low {
        background-color: rgba(34, 197, 94, 0.15);
        color: #4ade80;
        border: 1px solid #22c55e;
        padding: 0.6rem 1.2rem;
        border-radius: 10px;
        font-weight: 700;
        font-size: 1.2rem;
        display: inline-block;
    }
    
    .risk-badge-medium {
        background-color: rgba(234, 179, 8, 0.15);
        color: #facc15;
        border: 1px solid #eab308;
        padding: 0.6rem 1.2rem;
        border-radius: 10px;
        font-weight: 700;
        font-size: 1.2rem;
        display: inline-block;
    }
    
    .risk-badge-high {
        background-color: rgba(239, 68, 68, 0.15);
        color: #f87171;
        border: 1px solid #ef4444;
        padding: 0.6rem 1.2rem;
        border-radius: 10px;
        font-weight: 700;
        font-size: 1.2rem;
        display: inline-block;
    }
    
    /* Input Form Sections */
    .section-title {
        color: #38bdf8;
        font-size: 1.1rem;
        font-weight: 600;
        margin-bottom: 0.8rem;
        border-bottom: 2px solid #334155;
        padding-bottom: 0.4rem;
    }
</style>
""", unsafe_allow_html=True)

# Cache Model and Scaler Loading
@st.cache_resource
def load_all_artifacts():
    try:
        scaler = joblib.load(os.path.join(MODELS_DIR, 'scaler.pkl'))
        
        models = {
            'Stacked Ensemble': joblib.load(os.path.join(MODELS_DIR, 'stacking.pkl')),
            'LightGBM': joblib.load(os.path.join(MODELS_DIR, 'lightgbm.pkl')),
            'CatBoost': joblib.load(os.path.join(MODELS_DIR, 'catboost.pkl')),
            'XGBoost': joblib.load(os.path.join(MODELS_DIR, 'xgboost.pkl')),
            'Extra Trees': joblib.load(os.path.join(MODELS_DIR, 'extra_trees.pkl')),
            'Random Forest': joblib.load(os.path.join(MODELS_DIR, 'random_forest.pkl')),
            'Neural Network (MLP)': joblib.load(os.path.join(MODELS_DIR, 'neural_network_mlp.pkl'))
        }
        
        metrics_path = os.path.join(MODELS_DIR, 'model_metrics.json')
        if os.path.exists(metrics_path):
            with open(metrics_path, 'r') as f:
                metrics = json.load(f)
        else:
            metrics = {}
            
        return scaler, models, metrics
    except Exception as e:
        st.error(f"Error loading models or scaler: {e}. Please ensure model training script has executed.")
        return None, {}, {}

scaler, models_dict, model_metrics = load_all_artifacts()

# Sidebar Setup
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/heart-health.png", width=70)
    st.title("Control Panel")
    
    selected_model_name = st.selectbox(
        "🎯 Select Primary Model",
        list(models_dict.keys()),
        index=0,
        help="Choose between modern ensemble and gradient boosting classifiers."
    )
    
    st.divider()
    st.subheader("💡 Patient Input Presets")
    preset = st.radio(
        "Quick Fill Data:",
        ["Custom Input", "Healthy Adult (Low Risk)", "Hypertensive Patient (Moderate)", "Elderly Cardiac Patient (High Risk)"],
        index=0
    )
    
    st.divider()
    st.markdown("### 📊 Active Model Specs")
    if selected_model_name in model_metrics:
        m = model_metrics[selected_model_name]
        st.write(f"• **ROC-AUC**: `{m['ROC-AUC']:.3f}`")
        st.write(f"• **Accuracy**: `{m['Accuracy']*100:.1f}%`")
        st.write(f"• **Recall**: `{m['Recall']*100:.1f}%`")
        st.write(f"• **F1-Score**: `{m['F1-Score']:.3f}`")
    st.caption("Heart Disease Risk Stratification Engine v2.0")

# Header Banner
st.markdown("""
<div class="header-banner">
    <div class="header-title">🫀 Heart Disease Risk Stratification Engine</div>
    <div class="header-subtitle">Advanced Clinical Decision Support powered by LightGBM, CatBoost, XGBoost, Neural Nets & SHAP Explainability</div>
</div>
""", unsafe_allow_html=True)

# Preset Values Configuration
if preset == "Healthy Adult (Low Risk)":
    p_age, p_sex, p_cp, p_trestbps, p_chol = 35, 0, 0, 115, 180
    p_fbs, p_restecg, p_thalach, p_exang = 0, 0, 175, 0
    p_oldpeak, p_slope, p_ca, p_thal = 0.0, 1, 0, 1
elif preset == "Hypertensive Patient (Moderate)":
    p_age, p_sex, p_cp, p_trestbps, p_chol = 54, 1, 1, 142, 245
    p_fbs, p_restecg, p_thalach, p_exang = 0, 1, 148, 0
    p_oldpeak, p_slope, p_ca, p_thal = 1.2, 2, 1, 2
elif preset == "Elderly Cardiac Patient (High Risk)":
    p_age, p_sex, p_cp, p_trestbps, p_chol = 67, 1, 3, 165, 290
    p_fbs, p_restecg, p_thalach, p_exang = 1, 2, 110, 1
    p_oldpeak, p_slope, p_ca, p_thal = 2.8, 2, 3, 3
else:
    p_age, p_sex, p_cp, p_trestbps, p_chol = 55, 1, 0, 130, 230
    p_fbs, p_restecg, p_thalach, p_exang = 0, 0, 150, 0
    p_oldpeak, p_slope, p_ca, p_thal = 1.0, 1, 0, 2

# Main Navigation Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🏠 Overview & Benchmarks",
    "🧠 Predict Patient Risk",
    "🔬 Explainable AI (SHAP)",
    "📈 Analytics & Model Lab",
    "📄 Diagnostic Report"
])

# Tab 1: Executive Overview
with tab1:
    st.subheader("📌 Executive Overview & System Architecture")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown('<div class="metric-card"><div class="metric-value">96.1%</div><div class="metric-label">Peak ROC-AUC</div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="metric-card"><div class="metric-value">96.4%</div><div class="metric-label">Clinical Recall</div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="metric-card"><div class="metric-value">7 Models</div><div class="metric-label">Trained Classifiers</div></div>', unsafe_allow_html=True)
    with col4:
        st.markdown('<div class="metric-card"><div class="metric-value">SHAP XAI</div><div class="metric-label">Interpretability</div></div>', unsafe_allow_html=True)

    st.write("")
    st.write("---")
    
    c_left, c_right = st.columns([1.2, 1])
    with c_left:
        st.markdown("### 🎯 Purpose & Medical Significance")
        st.write("""
        Cardiovascular diseases (CVDs) remain the leading cause of mortality globally. Early diagnostic stratification allows 
        clinicians to intervene before critical events occur. 
        
        This system replaces basic legacy single-tree models with a **Multi-Tier Super Ensemble Engine** combining:
        - **LightGBM**: Fast, highly accurate histogram gradient boosting.
        - **CatBoost**: Categorical feature-aware symmetric tree boosting.
        - **XGBoost**: Extreme gradient boosting with regularized depth control.
        - **Extra Trees & Random Forest**: Randomized bagging ensembles.
        - **MLP Neural Network**: Deep non-linear feature transformation layers.
        - **Stacked Super Ensemble**: Meta-classifier optimal blending for maximum clinical sensitivity.
        """)
        
    with c_right:
        st.markdown("### 📋 Clinical Feature Definitions")
        st.dataframe(pd.DataFrame({
            'Feature': ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'],
            'Description': ['Patient Age in Years', 'Sex (0=Female, 1=Male)', 'Chest Pain Type (0-3)', 'Resting Blood Pressure (mmHg)', 'Serum Cholesterol (mg/dL)', 'Fasting Blood Sugar > 120 mg/dL', 'Resting ECG Results (0-2)', 'Max Heart Rate Achieved', 'Exercise Induced Angina (0/1)', 'ST Depression (oldpeak)', 'Slope of ST Segment (0-2)', 'Major Vessels Colored (0-4)', 'Thalassemia (1=Norm, 2=Fixed, 3=Reversable)']
        }), use_container_width=True, hide_index=True)

# Tab 2: Clinical Risk Prediction
with tab2:
    st.subheader("🩺 Enter Patient Diagnostic Data")
    
    with st.form("patient_data_form"):
        col_a, col_b, col_c = st.columns(3)
        
        with col_a:
            st.markdown('<div class="section-title">👤 Demographics & Vitals</div>', unsafe_allow_html=True)
            age = st.number_input("Age (Years)", 1, 120, int(p_age))
            sex = st.selectbox("Sex", options=[0, 1], format_func=lambda x: "Female (0)" if x==0 else "Male (1)", index=int(p_sex))
            trestbps = st.number_input("Resting Blood Pressure (mmHg)", 60, 240, int(p_trestbps))
            chol = st.number_input("Serum Cholesterol (mg/dL)", 100, 600, int(p_chol))
            fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dL", options=[0, 1], format_func=lambda x: "No (0)" if x==0 else "Yes (1)", index=int(p_fbs))
            
        with col_b:
            st.markdown('<div class="section-title">🫀 Cardiac Symptoms & ECG</div>', unsafe_allow_html=True)
            cp = st.selectbox("Chest Pain Type (cp)", options=[0, 1, 2, 3], 
                              format_func=lambda x: ["0: Typical Angina", "1: Atypical Angina", "2: Non-anginal Pain", "3: Asymptomatic"][x], index=int(p_cp))
            restecg = st.selectbox("Resting ECG (restecg)", options=[0, 1, 2], 
                                   format_func=lambda x: ["0: Normal", "1: ST-T Wave Abnormality", "2: Left Ventricular Hypertrophy"][x], index=int(p_restecg))
            thalach = st.number_input("Max Heart Rate Achieved (thalach)", 50, 230, int(p_thalach))
            exang = st.selectbox("Exercise Induced Angina (exang)", options=[0, 1], format_func=lambda x: "No (0)" if x==0 else "Yes (1)", index=int(p_exang))
            
        with col_c:
            st.markdown('<div class="section-title">📉 Advanced Diagnostic Tests</div>', unsafe_allow_html=True)
            oldpeak = st.number_input("ST Depression (oldpeak)", 0.0, 10.0, float(p_oldpeak), step=0.1)
            slope = st.selectbox("Slope of Peak Exercise ST Segment", options=[0, 1, 2], 
                                 format_func=lambda x: ["0: Upsloping", "1: Flat", "2: Downsloping"][x], index=int(p_slope))
            ca = st.selectbox("Major Vessels Colored by Fluoroscopy (ca)", options=[0, 1, 2, 3, 4], index=int(p_ca))
            thal = st.selectbox("Thalassemia (thal)", options=[0, 1, 2, 3], 
                                format_func=lambda x: ["0: Null/Unknown", "1: Normal", "2: Fixed Defect", "3: Reversible Defect"][x], index=int(p_thal))

        submit_btn = st.form_submit_button("⚡ Run Stratification & Explain", type="primary", use_container_width=True)

    # DataFrame for input
    patient_df = pd.DataFrame([[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]], 
                              columns=['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'])
    
    if scaler is not None and len(models_dict) > 0:
        patient_scaled = pd.DataFrame(scaler.transform(patient_df), columns=patient_df.columns)
        st.session_state['patient_df'] = patient_df
        st.session_state['patient_scaled'] = patient_scaled
        
        active_model = models_dict[selected_model_name]
        risk_prob = active_model.predict_proba(patient_scaled)[0][1]
        risk_percentage = risk_prob * 100
        st.session_state['last_risk_prob'] = risk_prob

        st.write("---")
        st.subheader("📊 Diagnostic Stratification Result")
        
        res_col1, res_col2 = st.columns([1, 1.2])
        
        with res_col1:
            st.markdown("#### Patient Risk Category")
            if risk_percentage < 35:
                st.markdown('<div class="risk-badge-low">🟢 LOW RISK (Probability: {:.1f}%)</div>'.format(risk_percentage), unsafe_allow_html=True)
                st.write("")
                st.success("✅ **Clinical Guidance**: Patient displays low likelihood of obstructive coronary artery disease. Maintain routine cardiovascular health guidelines and annual screening.")
            elif risk_percentage < 65:
                st.markdown('<div class="risk-badge-medium">🟡 MODERATE RISK (Probability: {:.1f}%)</div>'.format(risk_percentage), unsafe_allow_html=True)
                st.write("")
                st.warning("⚠️ **Clinical Guidance**: Patient exhibits intermediate risk. Recommend follow-up stress testing, echocardiogram, and lipid profile monitoring.")
            else:
                st.markdown('<div class="risk-badge-high">🔴 HIGH / CRITICAL RISK (Probability: {:.1f}%)</div>'.format(risk_percentage), unsafe_allow_html=True)
                st.write("")
                st.error("🚨 **Clinical Guidance**: High probability of active ischemic heart disease. Urgent cardiology referral, coronary angiography, and intensive lifestyle/pharmacotherapy indicated.")

        with res_col2:
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=risk_percentage,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': f"Risk Probability ({selected_model_name})", 'font': {'size': 18, 'color': '#ffffff'}},
                number={'suffix': "%", 'font': {'size': 32, 'color': '#38bdf8'}},
                gauge={
                    'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#ffffff"},
                    'bar': {'color': "#6366f1"},
                    'bgcolor': "#1e293b",
                    'borderwidth': 2,
                    'bordercolor': "#334155",
                    'steps': [
                        {'range': [0, 35], 'color': 'rgba(34, 197, 94, 0.3)'},
                        {'range': [35, 65], 'color': 'rgba(234, 179, 8, 0.3)'},
                        {'range': [65, 100], 'color': 'rgba(239, 68, 68, 0.3)'}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': risk_percentage
                    }
                }
            ))
            fig_gauge.update_layout(height=280, margin=dict(l=20, r=20, t=40, b=20), paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_gauge, use_container_width=True)

        st.write("---")
        st.subheader("🤝 Multi-Model Consensus Agreement")
        st.write("Compare predictions across all 7 advanced ML classifiers for this patient:")
        
        all_preds = []
        for m_name, model_obj in models_dict.items():
            prob_val = model_obj.predict_proba(patient_scaled)[0][1] * 100
            all_preds.append({'Model': m_name, 'Risk Probability (%)': round(prob_val, 1)})
            
        preds_df = pd.DataFrame(all_preds)
        
        fig_bar = px.bar(
            preds_df, 
            x='Model', 
            y='Risk Probability (%)', 
            color='Risk Probability (%)',
            color_continuous_scale=['#22c55e', '#eab308', '#ef4444'],
            range_color=[0, 100],
            text_auto=True
        )
        fig_bar.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#ffffff"),
            height=320,
            margin=dict(l=20, r=20, t=20, b=20)
        )
        st.plotly_chart(fig_bar, use_container_width=True)

# Tab 3: Explainable AI (SHAP)
with tab3:
    st.subheader("🔬 Explainable AI (SHAP Waterfall Breakdown)")
    st.write("SHAP (SHapley Additive exPlanations) breaks down exact positive & negative contributions of each diagnostic factor for this patient.")
    
    if 'patient_scaled' in st.session_state:
        patient_scaled = st.session_state['patient_scaled']
        
        try:
            # Extract tree model for SHAP
            explainer_model = models_dict['LightGBM']
            explainer = shap.TreeExplainer(explainer_model)
            shap_values = explainer(patient_scaled)
            
            c1, c2 = st.columns([1.2, 1])
            with c1:
                st.markdown("#### Patient Local Feature Contribution Plot")
                fig_shap, ax = plt.subplots(figsize=(9, 5))
                fig_shap.patch.set_facecolor('#0f172a')
                ax.set_facecolor('#0f172a')
                shap.plots.waterfall(shap_values[0], show=False)
                plt.xticks(color='white')
                plt.yticks(color='white')
                st.pyplot(fig_shap)
                plt.close()
                
            with c2:
                st.markdown("#### 💡 Clinical Feature Impact Analysis")
                top_features = pd.DataFrame({
                    'Feature': patient_scaled.columns,
                    'Patient Value': st.session_state['patient_df'].iloc[0].values,
                    'SHAP Contribution': shap_values.values[0]
                }).sort_values(by='SHAP Contribution', key=abs, ascending=False)
                
                st.dataframe(
                    top_features.style.format({'Patient Value': '{:.1f}', 'SHAP Contribution': '{:+.3f}'}),
                    use_container_width=True,
                    hide_index=True
                )
                
                st.info("➕ Positive SHAP values push patient risk **higher**.\n\n➖ Negative SHAP values pull patient risk **lower**.")
        except Exception as ex:
            st.error(f"Error computing SHAP waterfall plot: {ex}")
    else:
        st.warning("Please submit patient details in the 'Predict Patient Risk' tab first.")

# Tab 4: Analytics & Model Lab
with tab4:
    st.subheader("📈 Machine Learning Performance Laboratory")
    
    if len(model_metrics) > 0:
        st.markdown("### 🏆 Comprehensive Model Leaderboard")
        m_df = pd.DataFrame(model_metrics).T
        display_cols = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC', 'PR-AUC', 'Log Loss']
        
        st.dataframe(
            m_df[display_cols].style.highlight_max(axis=0, color='rgba(99, 102, 241, 0.4)').format('{:.3f}'),
            use_container_width=True
        )
        
        st.write("---")
        st.markdown("### ⚡ Interactive Metric Comparison")
        selected_metric = st.selectbox("Select Metric to Visualize", display_cols, index=4)
        
        metric_series = m_df[selected_metric].sort_values(ascending=True)
        fig_metric = px.bar(
            x=metric_series.values,
            y=metric_series.index,
            orientation='h',
            title=f"Models Ranked by {selected_metric}",
            labels={'x': selected_metric, 'y': 'Model'},
            color=metric_series.values,
            color_continuous_scale='Viridis'
        )
        fig_metric.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#ffffff"),
            height=360
        )
        st.plotly_chart(fig_metric, use_container_width=True)

# Tab 5: Diagnostic Report Generator
with tab5:
    st.subheader("📄 Printable Diagnostic Summary Report")
    
    if 'patient_df' in st.session_state and 'last_risk_prob' in st.session_state:
        pdf_df = st.session_state['patient_df'].iloc[0]
        prob_val = st.session_state['last_risk_prob'] * 100
        
        if prob_val < 35:
            risk_tier = "Low Risk"
            badge_color = "#22c55e"
        elif prob_val < 65:
            risk_tier = "Moderate Risk"
            badge_color = "#eab308"
        else:
            risk_tier = "High Risk"
            badge_color = "#ef4444"

        report_html = f"""
        <div style="background-color: #1e293b; padding: 2rem; border-radius: 12px; border: 1px solid #334155; color: #ffffff;">
            <h2 style="color: #38bdf8; margin-top: 0;">🏥 Heart Disease Risk Diagnostic Report</h2>
            <p><strong>Primary Classification Model:</strong> {selected_model_name}</p>
            <hr style="border-color: #334155;" />
            <h3 style="color: {badge_color};">Stratified Status: {risk_tier} ({prob_val:.1f}%)</h3>
            <h4>Patient Clinical Profile:</h4>
            <ul>
                <li><strong>Age:</strong> {pdf_df['age']} years | <strong>Sex:</strong> {'Male' if pdf_df['sex']==1 else 'Female'}</li>
                <li><strong>Blood Pressure:</strong> {pdf_df['trestbps']} mmHg | <strong>Serum Cholesterol:</strong> {pdf_df['chol']} mg/dL</li>
                <li><strong>Chest Pain Type:</strong> {pdf_df['cp']} | <strong>Max Heart Rate:</strong> {pdf_df['thalach']} bpm</li>
                <li><strong>ST Depression (oldpeak):</strong> {pdf_df['oldpeak']} | <strong>Major Vessels (ca):</strong> {pdf_df['ca']}</li>
            </ul>
            <hr style="border-color: #334155;" />
            <p style="font-size: 0.85rem; color: #94a3b8;">Report generated automatically by Heart Disease AI Stratification System.</p>
        </div>
        """
        
        st.markdown(report_html, unsafe_allow_html=True)
        st.write("")
        st.download_button(
            "📥 Download Diagnostic Summary (HTML/Report)",
            data=report_html,
            file_name="heart_disease_risk_report.html",
            mime="text/html"
        )
    else:
        st.warning("Please submit patient clinical details in the 'Predict Patient Risk' tab first.")
