import nbformat as nbf
import os

os.makedirs('notebooks', exist_ok=True)
os.makedirs('models', exist_ok=True)
os.makedirs('images', exist_ok=True)
os.makedirs('reports', exist_ok=True)

def create_notebook(filename, cells_content):
    nb = nbf.v4.new_notebook()
    cells = []
    for c_type, content in cells_content:
        if c_type == 'markdown':
            cells.append(nbf.v4.new_markdown_cell(content))
        elif c_type == 'code':
            cells.append(nbf.v4.new_code_cell(content))
    nb['cells'] = cells
    with open(filename, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)

# 01_EDA.ipynb
eda_cells = [
    ('markdown', '# 🫀 Heart Disease Risk Stratification - Clinical Exploratory Data Analysis'),
    ('markdown', '## 1. Import Libraries & Setup'),
    ('code', '''import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

sns.set_theme(style="whitegrid", palette="muted")
'''),
    ('markdown', '## 2. Load UCI Cleveland Heart Disease Dataset (Unscaled)'),
    ('code', '''df = pd.read_csv('../data/heart.csv')
print(f"Dataset Shape: {df.shape}")
display(df.head())
print(df.info())
'''),
    ('markdown', '## 3. Data Cleaning & Binarization'),
    ('code', '''# Target Variable: 0 = No Disease, >0 = Disease Present
if df['target'].max() > 1:
    df['target'] = (df['target'] > 0).astype(int)

# Replace '?' with NaN
df.replace(['?', 'None', 'NA'], np.nan, inplace=True)
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors='coerce')

print("Missing values per column:\\n", df.isnull().sum())
print("\\nTarget class distribution:\\n", df['target'].value_counts())
'''),
    ('markdown', '## 4. Visualizing Clinical Features & Correlations (Unscaled True Physiological Units)'),
    ('code', '''# 1. Target Distribution
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x='target', palette=['#10b981', '#f43f5e'])
plt.title('Cardiovascular Disease Prevalence (0 = No Disease, 1 = Disease)')
plt.xlabel('Diagnosis Status')
plt.ylabel('Patient Count')
plt.show()

# 2. Age Distribution (Unscaled in Years)
plt.figure(figsize=(8, 4))
sns.histplot(data=df, x='age', hue='target', kde=True, palette=['#10b981', '#f43f5e'])
plt.title('Patient Age Distribution (Real Physiological Units: Years)')
plt.xlabel('Age (Years)')
plt.show()

# 3. Chest Pain Type (1: Typical, 2: Atypical, 3: Non-Anginal, 4: Asymptomatic)
plt.figure(figsize=(8, 4))
sns.countplot(data=df, x='cp', hue='target', palette=['#10b981', '#f43f5e'])
plt.title('Chest Pain Type vs. Cardiac Disease')
plt.xlabel('Chest Pain Type (1: Typical, 2: Atypical, 3: Non-Anginal, 4: Asymptomatic)')
plt.show()

# 4. Correlation Heatmap on Unscaled Data (df_raw.corr())
plt.figure(figsize=(11, 9))
corr = df.dropna().corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='vlag', vmin=-1, vmax=1, linewidths=0.5)
plt.title('Unscaled Clinical Feature Correlation Heatmap (df_raw.corr())')
plt.show()
''')
]

# 02_Preprocessing.ipynb
prep_cells = [
    ('markdown', '# ⚙️ Zero-Data-Leakage Clinical Preprocessing Pipeline'),
    ('code', '''import sys
sys.path.append('..')
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from utils import create_preprocessor, CLINICAL_FEATURES_ORDER

# Load raw dataset
df = pd.read_csv('../data/heart.csv')
if 'target' not in df.columns and 'num' in df.columns:
    df.rename(columns={'num': 'target'}, inplace=True)

df['target'] = (pd.to_numeric(df['target'], errors='coerce') > 0).astype(int)
df.replace(['?', 'None', 'NA'], np.nan, inplace=True)
for col in CLINICAL_FEATURES_ORDER:
    df[col] = pd.to_numeric(df[col], errors='coerce')

X = df[CLINICAL_FEATURES_ORDER]
y = df['target']

# Stratified 80/20 train/test split (random_state=42 everywhere)
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Fit ColumnTransformer STRICTLY on X_train to prevent data leakage
preprocessor = create_preprocessor()
preprocessor.fit(X_train_raw)

joblib.dump(preprocessor, '../models/preprocessor.pkl')
print("✅ Preprocessor successfully fitted on X_train only and saved to models/preprocessor.pkl")
''')
]

# 03_ModelBuilding.ipynb
model_cells = [
    ('markdown', '# 🤖 Upgraded Modern ML Architecture: GBDTs, Tabular MLP & Calibrated Stacking'),
    ('code', '''import sys
sys.path.append('..')
import json
import pandas as pd
from train import train_and_benchmark

# Run comprehensive reproducible training and 5-fold cross-validation
train_and_benchmark()

# Display benchmark results
with open('../models/model_metrics.json', 'r') as f:
    metrics = json.load(f)

df_results = pd.DataFrame(metrics).T[['Accuracy', 'Recall (Sensitivity)', 'Precision', 'F1-Score', 'ROC-AUC', 'Brier Calibration Loss']]
display(df_results.sort_values(by='ROC-AUC', ascending=False))
''')
]

# 04_SHAP_Explainability.ipynb
shap_cells = [
    ('markdown', '# 🔍 Patient-Level Explainable AI (SHAP) on Calibrated Stacking Ensemble'),
    ('code', '''import sys
sys.path.append('..')
import joblib
import pandas as pd
from utils import explain_patient_kernel_shap, PATIENT_PRESETS

# Load model, preprocessor, and training background
model = joblib.load('../models/stacking.pkl')
preprocessor = joblib.load('../models/preprocessor.pkl')
X_train_raw = pd.read_csv('../data/X_train_raw.csv')

# Test patient from presets
patient_df = pd.DataFrame([PATIENT_PRESETS['High-Risk Profile']])

# Compute local Kernel SHAP with one-hot indicators aggregated back to 13 unscaled clinical features
df_shap, base_val = explain_patient_kernel_shap(model, preprocessor, patient_df, X_train_raw, nsamples=60)
print(f"Base Value (Expected Probability): {base_val:.3f}")
display(df_shap[['Clinical Feature', 'Unscaled Patient Value', 'SHAP Contribution', 'Direction']])
''')
]

create_notebook('notebooks/01_EDA.ipynb', eda_cells)
create_notebook('notebooks/02_Preprocessing.ipynb', prep_cells)
create_notebook('notebooks/03_Advanced_ModelBuilding.ipynb', model_cells)
create_notebook('notebooks/04_SHAP_Explainability.ipynb', shap_cells)

print("[SUCCESS] Successfully generated all upgraded notebooks!")
