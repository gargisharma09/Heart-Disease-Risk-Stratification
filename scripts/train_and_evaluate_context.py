import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)
from xgboost import XGBClassifier

os.environ["LOKY_MAX_CPU_COUNT"] = "4"

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
REPORTS_DIR = os.path.join(BASE_DIR, 'reports')
FIGURES_DIR = os.path.join(REPORTS_DIR, 'figures')

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

FEATURE_COLS = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
    'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'
]

def main():
    print("[1] Loading data/heart.csv...")
    df = pd.read_csv(os.path.join(DATA_DIR, 'heart.csv'))
    
    # Binarize target: 0 if 0, 1 if > 0
    df['target'] = (df['target'] > 0).astype(int)
    
    # Missing values represented as '?' or NaN
    df.replace('?', np.nan, inplace=True)
    for col in FEATURE_COLS:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        
    X = df[FEATURE_COLS]
    y = df['target']
    
    # Stratified 80/20 split (random_state=42 everywhere)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")
    
    # Preprocessing pipeline: Median imputer + StandardScaler (fitted on TRAIN only)
    preprocessor = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    # 4 Base Learners according to CONTEXT.md
    base_models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100, max_depth=5),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42, n_estimators=100, max_depth=3, learning_rate=0.05),
        'XGBoost': XGBClassifier(random_state=42, n_estimators=100, max_depth=3, learning_rate=0.03, reg_alpha=0.5, reg_lambda=1.5, eval_metric='logloss')
    }
    
    # Meta-learner: LogisticRegression
    meta_learner = LogisticRegression(random_state=42)
    
    # Stacking Classifier: cv=5, stack_method="predict_proba"
    stack_estimators = [
        ('lr', base_models['Logistic Regression']),
        ('rf', base_models['Random Forest']),
        ('gb', base_models['Gradient Boosting']),
        ('xgb', base_models['XGBoost'])
    ]
    
    stacking_clf = StackingClassifier(
        estimators=stack_estimators,
        final_estimator=meta_learner,
        cv=5,
        stack_method='predict_proba',
        n_jobs=1
    )
    
    # Combine into 5 models
    all_raw_models = {
        **base_models,
        'Stacking Classifier': stacking_clf
    }
    
    # Build complete Pipelines for each model
    all_models_dict = {}
    test_metrics = {}
    cv_metrics = {}
    roc_data = {}
    cms = {}
    
    cv_strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
    
    print("[2] Training models & evaluating metrics...")
    for name, clf in all_raw_models.items():
        pipe = Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', clf)
        ])
        
        # 5-fold CV on train set
        print(f"  -> Cross-validating {name}...")
        cv_res = cross_validate(pipe, X_train, y_train, cv=cv_strat, scoring=scoring, n_jobs=1)
        cv_metrics[name] = {
            'Accuracy': f"{np.mean(cv_res['test_accuracy']):.3f} ± {np.std(cv_res['test_accuracy']):.3f}",
            'Precision': f"{np.mean(cv_res['test_precision']):.3f} ± {np.std(cv_res['test_precision']):.3f}",
            'Recall': f"{np.mean(cv_res['test_recall']):.3f} ± {np.std(cv_res['test_recall']):.3f}",
            'F1': f"{np.mean(cv_res['test_f1']):.3f} ± {np.std(cv_res['test_f1']):.3f}",
            'ROC-AUC': f"{np.mean(cv_res['test_roc_auc']):.3f} ± {np.std(cv_res['test_roc_auc']):.3f}"
        }
        
        # Fit on train set
        pipe.fit(X_train, y_train)
        all_models_dict[name] = pipe
        
        # Test metrics
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        
        test_metrics[name] = {
            'Accuracy': round(float(accuracy_score(y_test, y_pred)), 3),
            'Precision': round(float(precision_score(y_test, y_pred)), 3),
            'Recall': round(float(recall_score(y_test, y_pred)), 3),
            'F1': round(float(f1_score(y_test, y_pred)), 3),
            'ROC-AUC': round(float(roc_auc_score(y_test, y_prob)), 3)
        }
        
        cm = confusion_matrix(y_test, y_pred)
        cms[name] = cm
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data[name] = (fpr, tpr, roc_auc_score(y_test, y_prob))
        
    print("[3] Saving models/all_models.pkl...")
    joblib.dump(all_models_dict, os.path.join(MODELS_DIR, 'all_models.pkl'))
    
    # Also save preprocessor and individual models for backward compatibility
    joblib.dump(all_models_dict['Stacking Classifier'].named_steps['preprocessor'], os.path.join(MODELS_DIR, 'preprocessor.pkl'))
    joblib.dump(all_models_dict['Stacking Classifier'], os.path.join(MODELS_DIR, 'stacking.pkl'))
    
    # Save reports/metrics.json
    metrics_json_content = {
        'total_patients': len(df),
        'train_set_size': len(X_train),
        'test_set_size': len(X_test),
        'test_metrics': test_metrics,
        'cv_metrics_mean_std': cv_metrics,
        'note': 'Dataset size is 303 patients from the UCI Heart Disease (Cleveland) dataset.'
    }
    
    print("[4] Saving reports/metrics.json...")
    with open(os.path.join(REPORTS_DIR, 'metrics.json'), 'w') as f:
        json.dump(metrics_json_content, f, indent=4)
        
    print("[5] Generating figures in reports/figures/...")
    # 1. Confusion Matrices
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    for idx, (name, cm) in enumerate(cms.items()):
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx], cbar=False)
        axes[idx].set_title(name, fontsize=11, fontweight='bold')
        axes[idx].set_xlabel('Predicted')
        axes[idx].set_ylabel('Actual')
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'fig11_confusion_matrices.png'), dpi=200)
    plt.close()
    
    # 2. ROC Curves
    plt.figure(figsize=(8, 6))
    for name, (fpr, tpr, auc) in roc_data.items():
        lw = 2.5 if 'Stacking' in name else 1.5
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", linewidth=lw)
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.6, label='Random Chance')
    plt.xlabel('False Positive Rate', fontsize=11)
    plt.ylabel('True Positive Rate', fontsize=11)
    plt.title('Receiver Operating Characteristic (ROC) Curves', fontsize=13, fontweight='bold')
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'fig12_roc_curves.png'), dpi=200)
    plt.close()
    
    # 3. Global SHAP Feature Importance Bar Plot
    print("  -> Computing global SHAP...")
    stack_pipe = all_models_dict['Stacking Classifier']
    preproc = stack_pipe.named_steps['preprocessor']
    stack_model = stack_pipe.named_steps['classifier']
    
    X_train_trans = preproc.transform(X_train)
    bg = shap.kmeans(X_train_trans, 20)
    explainer = shap.KernelExplainer(lambda x: stack_model.predict_proba(x)[:, 1], bg)
    X_test_trans = preproc.transform(X_test[:25])
    shap_vals = explainer.shap_values(X_test_trans, nsamples=50, silent=True)
    
    plt.figure(figsize=(9, 6))
    shap.summary_plot(shap_vals, X_test[:25], plot_type="bar", show=False)
    plt.title('Global SHAP Feature Importance (Stacking Classifier)', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'fig13_shap_global_bar.png'), dpi=200)
    plt.close()
    
    print("[6] Identifying real sample Low-Risk and High-Risk patient rows from data/heart.csv...")
    preds_all = stack_pipe.predict_proba(X)[:, 1]
    
    # Negative row (target == 0) with lowest probability
    neg_indices = df[df['target'] == 0].index
    best_low_idx = neg_indices[np.argmin(preds_all[neg_indices])]
    
    # Positive row (target == 1) with highest probability
    pos_indices = df[df['target'] == 1].index
    best_high_idx = pos_indices[np.argmax(preds_all[pos_indices])]
    
    print(f"Sample Low-Risk Row Index: {best_low_idx}, True Target: {df.loc[best_low_idx, 'target']}, Predicted Prob: {preds_all[best_low_idx]:.3f}")
    print(df.loc[best_low_idx, FEATURE_COLS].to_dict())
    
    print(f"Sample High-Risk Row Index: {best_high_idx}, True Target: {df.loc[best_high_idx, 'target']}, Predicted Prob: {preds_all[best_high_idx]:.3f}")
    print(df.loc[best_high_idx, FEATURE_COLS].to_dict())
    
    print("[SUCCESS] All models, metrics, figures, and sample rows verified and saved!")

if __name__ == '__main__':
    main()
