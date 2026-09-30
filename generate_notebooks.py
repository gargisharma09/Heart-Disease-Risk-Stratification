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
    ('markdown', '# 🫀 Heart Disease Risk Stratification - Advanced EDA & Data Intelligence'),
    ('markdown', '## 1. Import Libraries & Setup'),
    ('code', '''import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as gg

import warnings
warnings.filterwarnings('ignore')

sns.set_theme(style="whitegrid")
'''),
    ('markdown', '## 2. Load UCI Heart Disease Dataset'),
    ('code', '''df = pd.read_csv('../data/heart.csv')
print(f"Dataset Shape: {df.shape}")
display(df.head())
print(df.info())
'''),
    ('markdown', '## 3. Data Cleaning & Label Encoding'),
    ('code', '''# Target Variable: 0 = No Disease, >0 = Disease Present
if df['target'].max() > 1:
    df['target'] = df['target'].apply(lambda x: 1 if x > 0 else 0)

# Replace UCI placeholder missing values
df.replace('?', np.nan, inplace=True)
df['ca'] = pd.to_numeric(df['ca'], errors='coerce')
df['thal'] = pd.to_numeric(df['thal'], errors='coerce')

print("Missing values per column:\\n", df.isnull().sum())
df_eda = df.dropna()
'''),
    ('markdown', '## 4. Visualizing Demographics & Medical Attributes'),
    ('code', '''# 1. Target Distribution
plt.figure(figsize=(6,4))
sns.countplot(data=df_eda, x='target', palette='Set2')
plt.title('Heart Disease Prevalence (0 = Low Risk, 1 = High Risk)')
plt.xlabel('Heart Disease Status')
plt.ylabel('Patient Count')
plt.show()

# 2. Age vs Cardiac Risk
plt.figure(figsize=(9,5))
sns.histplot(data=df_eda, x='age', hue='target', kde=True, palette='coolwarm')
plt.title('Age Distribution Stratified by Risk')
plt.show()

# 3. Chest Pain Type (cp) vs Risk
plt.figure(figsize=(8,5))
sns.countplot(data=df_eda, x='cp', hue='target', palette='viridis')
plt.title('Chest Pain Types (0: Typical, 1: Atypical, 2: Non-anginal, 3: Asymptomatic)')
plt.show()

# 4. Interactive Feature Correlation Matrix
corr = df_eda.apply(pd.to_numeric).corr()
plt.figure(figsize=(12,10))
sns.heatmap(corr, annot=True, cmap='mako', fmt='.2f', linewidths=0.5)
plt.title('Feature Correlation Heatmap')
plt.show()
''')
]

# 02_Preprocessing.ipynb
prep_cells = [
    ('markdown', '# ⚙️ Feature Engineering, Outlier Treatment & Scaler Pipeline'),
    ('code', '''import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv('../data/heart.csv')

# Binary target conversion
if df['target'].max() > 1:
    df['target'] = df['target'].apply(lambda x: 1 if x > 0 else 0)

# Impute missing values with median
df.replace('?', np.nan, inplace=True)
df['ca'] = pd.to_numeric(df['ca'], errors='coerce').fillna(df['ca'].median())
df['thal'] = pd.to_numeric(df['thal'], errors='coerce').fillna(df['thal'].median())

# Outlier Capping via Interquartile Range (IQR)
num_cols = ['trestbps', 'chol', 'thalach', 'oldpeak']
for col in num_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    df[col] = np.clip(df[col], lower_bound, upper_bound)

X = df.drop('target', axis=1)
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X.columns)

# Save preprocessed splits
X_train_scaled.to_csv('../data/X_train_scaled.csv', index=False)
X_test_scaled.to_csv('../data/X_test_scaled.csv', index=False)
y_train.to_csv('../data/y_train.csv', index=False)
y_test.to_csv('../data/y_test.csv', index=False)
joblib.dump(scaler, '../models/scaler.pkl')

print("✅ Data Preprocessing & Scaling Completed Successfully.")
''')
]

# 03_Advanced_ModelBuilding.ipynb
model_cells = [
    ('markdown', '# 🤖 Advanced Machine Learning Engine & Stacked Ensemble'),
    ('markdown', 'Train modern classifiers: LightGBM, CatBoost, XGBoost, Extra Trees, Random Forest, MLP Neural Net, and Stacked Super Ensemble.'),
    ('code', '''import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, StackingClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix, roc_curve
)

X_train = pd.read_csv('../data/X_train_scaled.csv')
X_test = pd.read_csv('../data/X_test_scaled.csv')
y_train = pd.read_csv('../data/y_train.csv').squeeze()
y_test = pd.read_csv('../data/y_test.csv').squeeze()

models = {
    'LightGBM': LGBMClassifier(n_estimators=150, learning_rate=0.03, random_state=42, verbose=-1),
    'CatBoost': CatBoostClassifier(iterations=200, learning_rate=0.04, depth=5, random_seed=42, verbose=0),
    'XGBoost': XGBClassifier(n_estimators=150, learning_rate=0.03, max_depth=4, random_state=42, eval_metric='logloss'),
    'Random Forest': RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42),
    'Extra Trees': ExtraTreesClassifier(n_estimators=150, max_depth=6, random_state=42),
    'Neural Network (MLP)': MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
}

results = []
trained_models = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    results.append({
        'Model': name,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1-Score': f1_score(y_test, y_pred),
        'ROC-AUC': roc_auc_score(y_test, y_prob),
        'PR-AUC': average_precision_score(y_test, y_prob)
    })
    trained_models[name] = model

results_df = pd.DataFrame(results)
display(results_df.sort_values(by='ROC-AUC', ascending=False))
'''),
    ('markdown', '## Multi-Tier Stacked Ensemble Super Learner'),
    ('code', '''estimators = [(k.lower().replace(' ', '_'), v) for k, v in trained_models.items()]

stack_model = StackingClassifier(
    estimators=estimators,
    final_estimator=LogisticRegression(C=0.5, random_state=42),
    cv=5
)

stack_model.fit(X_train, y_train)
y_pred_stack = stack_model.predict(X_test)
y_prob_stack = stack_model.predict_proba(X_test)[:, 1]

stack_metrics = {
    'Model': 'Stacked Super Ensemble',
    'Accuracy': accuracy_score(y_test, y_pred_stack),
    'Precision': precision_score(y_test, y_pred_stack),
    'Recall': recall_score(y_test, y_pred_stack),
    'F1-Score': f1_score(y_test, y_pred_stack),
    'ROC-AUC': roc_auc_score(y_test, y_prob_stack),
    'PR-AUC': average_precision_score(y_test, y_prob_stack)
}

results_df = pd.concat([results_df, pd.DataFrame([stack_metrics])], ignore_index=True)
display(results_df.sort_values(by='ROC-AUC', ascending=False))

# Save Stacking Model
joblib.dump(stack_model, '../models/stacking.pkl')
'''),
    ('markdown', '## ROC Curve Comparison Across All Models'),
    ('code', '''plt.figure(figsize=(10, 7))

for name, model in trained_models.items():
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_val = roc_auc_score(y_test, y_prob)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.3f})")

# Stacking ROC
fpr_s, tpr_s, _ = roc_curve(y_test, y_prob_stack)
auc_s = roc_auc_score(y_test, y_prob_stack)
plt.plot(fpr_s, tpr_s, label=f"Stacked Ensemble (AUC = {auc_s:.3f})", linewidth=3, color='black')

plt.plot([0, 1], [0, 1], 'k--', label='Random Guessing')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves - Modern Model Evaluation')
plt.legend(loc='lower right')
plt.savefig('../images/roc_curves.png', bbox_inches='tight')
plt.show()
''')
]

# 04_SHAP_Explainability.ipynb
shap_cells = [
    ('markdown', '# 🔍 Explainable AI (XAI) using SHAP & Feature Interpretability'),
    ('code', '''import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

X_train = pd.read_csv('../data/X_train_scaled.csv')
X_test = pd.read_csv('../data/X_test_scaled.csv')
stack_model = joblib.load('../models/stacking.pkl')

# Extract LightGBM or XGBoost estimator for TreeExplainer
lgb_model = stack_model.named_estimators_['lightgbm']

explainer = shap.TreeExplainer(lgb_model)
shap_values = explainer(X_test)

# 1. SHAP Summary Plot
plt.figure()
shap.summary_plot(shap_values, X_test, show=False)
plt.savefig('../images/shap_summary.png', bbox_inches='tight')
plt.show()

# 2. Local Patient Breakdown (Waterfall)
plt.figure()
shap.plots.waterfall(shap_values[0], show=False)
plt.savefig('../images/shap_waterfall.png', bbox_inches='tight')
plt.show()
''')
]

create_notebook('notebooks/01_EDA.ipynb', eda_cells)
create_notebook('notebooks/02_Preprocessing.ipynb', prep_cells)
create_notebook('notebooks/03_Advanced_ModelBuilding.ipynb', model_cells)
create_notebook('notebooks/04_SHAP_Explainability.ipynb', shap_cells)

print("[SUCCESS] Successfully generated all upgraded notebooks!")
