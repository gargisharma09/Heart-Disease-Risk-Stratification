import os
import sys
import matplotlib.pyplot as plt
import numpy as np

# Ensure parent directory is in python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.pdf_generator import generate_pdf_report

def main():
    print("[TEST] Running test_pdf_report.py...")
    
    # Sample High-Risk Patient (Row 206 from data/heart.csv)
    sample_patient = {
        'age': 58.0,
        'sex': 1.0,
        'cp': 4.0,
        'trestbps': 128.0,
        'chol': 259.0,
        'fbs': 0.0,
        'restecg': 2.0,
        'thalach': 130.0,
        'exang': 1.0,
        'oldpeak': 3.0,
        'slope': 2.0,
        'ca': 2.0,
        'thal': 7.0
    }
    
    sample_model_comparison = {
        'Logistic Regression': 0.885,
        'Random Forest': 0.892,
        'Gradient Boosting': 0.870,
        'XGBoost': 0.912,
        'Stacking Classifier': 0.934
    }
    
    # Generate a temporary synthetic waterfall plot image for testing
    temp_img_path = os.path.join(os.path.dirname(__file__), 'temp_test_shap.png')
    fig, ax = plt.subplots(figsize=(8, 4))
    features = ['ca', 'oldpeak', 'thal', 'cp', 'thalach', 'sex', 'age']
    shap_vals = [0.24, 0.18, 0.15, 0.11, -0.09, 0.05, 0.03]
    colors = ['#f43f5e' if v > 0 else '#06b6d4' for v in shap_vals]
    ax.barh(features, shap_vals, color=colors)
    ax.set_title("Sample Local SHAP Feature Attribution", fontsize=11, fontweight='bold')
    ax.set_xlabel("SHAP Impact on Predicted Probability")
    plt.tight_layout()
    plt.savefig(temp_img_path, dpi=150)
    plt.close()
    
    output_pdf_path = os.path.join(os.path.dirname(__file__), 'sample_clinical_report.pdf')
    
    pdf_bytes = generate_pdf_report(
        patient_dict=sample_patient,
        risk_level="High Risk",
        risk_prob=0.934,
        model_comparison=sample_model_comparison,
        shap_img_path=temp_img_path
    )
    
    with open(output_pdf_path, 'wb') as f:
        f.write(pdf_bytes)
        
    pdf_size = os.path.getsize(output_pdf_path)
    print(f"[SUCCESS] Sample PDF written to: {output_pdf_path}")
    print(f"Sample PDF File Size: {pdf_size} bytes ({pdf_size / 1024:.2f} KB)")
    
    # Clean up temp image
    if os.path.exists(temp_img_path):
        os.remove(temp_img_path)

if __name__ == '__main__':
    main()
