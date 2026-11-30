import os
import tempfile
from datetime import datetime
import pandas as pd
from fpdf import FPDF

FEATURE_LABELS = {
    'age': 'Age (yrs)',
    'sex': 'Sex',
    'cp': 'Chest Pain (cp)',
    'trestbps': 'Resting BP (mmHg)',
    'chol': 'Cholesterol (mg/dL)',
    'fbs': 'Fasting Sugar > 120',
    'restecg': 'Resting ECG',
    'thalach': 'Max HR (bpm)',
    'exang': 'Exercise Angina',
    'oldpeak': 'ST Depr (oldpeak)',
    'slope': 'ST Slope',
    'ca': 'Fluoroscopy (ca)',
    'thal': 'Thallium (thal)'
}

def format_feature_val(col, val):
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

def generate_pdf_report(patient_dict, risk_level, risk_prob, model_comparison, shap_img_path=None):
    """
    Generates a clean one-page clinical assessment PDF report using fpdf2.
    """
    pdf = FPDF(orientation='P', unit='mm', format='A4')
    pdf.set_auto_page_break(auto=False)
    pdf.add_page()
    
    # Margins: 10mm left, right, top
    pdf.set_margins(10, 10, 10)
    pdf.set_y(10)
    
    # 1. Header & Title
    pdf.set_font('Helvetica', 'B', 15)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 7, 'CardioStrat: Heart Disease Risk Assessment Report', new_x='LMARGIN', new_y='NEXT', align='C')
    
    # 2. Date and Time
    pdf.set_font('Helvetica', '', 9)
    pdf.set_text_color(100, 116, 139)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    pdf.cell(0, 5, f'Evaluation Date & Time: {now_str}', new_x='LMARGIN', new_y='NEXT', align='C')
    pdf.ln(2)
    
    # 3. Risk Level and Probability Banner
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
    
    # 4. Input Summary Table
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
        # Left feature
        k1, v1 = col1_items[i]
        lbl1 = FEATURE_LABELS.get(k1, k1)
        fmt1 = format_feature_val(k1, v1)
        
        pdf.set_font('Helvetica', 'B', 8)
        pdf.cell(30, 4.5, f" {lbl1}", border=1, fill=True)
        pdf.set_font('Helvetica', '', 8)
        pdf.cell(65, 4.5, f" {fmt1}", border=1)
        
        # Right feature
        if i < len(col2_items):
            k2, v2 = col2_items[i]
            lbl2 = FEATURE_LABELS.get(k2, k2)
            fmt2 = format_feature_val(k2, v2)
            pdf.set_font('Helvetica', 'B', 8)
            pdf.cell(30, 4.5, f" {lbl2}", border=1, fill=True)
            pdf.set_font('Helvetica', '', 8)
            pdf.cell(65, 4.5, f" {fmt2}", border=1, new_x='LMARGIN', new_y='NEXT')
        else:
            pdf.cell(95, 4.5, "", border=1, new_x='LMARGIN', new_y='NEXT')
            
    pdf.ln(3)
    
    # 5. Model Comparison Values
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
    
    # 6. SHAP Waterfall Image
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
        
    # 7. Medical Disclaimer (Required line)
    pdf.set_y(282)
    pdf.set_font('Helvetica', 'B', 8.5)
    pdf.set_text_color(100, 116, 139)
    pdf.cell(0, 5, 'Decision-support tool, not a medical diagnosis.', new_x='LMARGIN', new_y='NEXT', align='C')
    
    return bytes(pdf.output())
