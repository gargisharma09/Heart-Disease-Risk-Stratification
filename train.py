import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, brier_score_loss,
    confusion_matrix, roc_curve
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

# Import shared preprocessing pipeline and constants
from utils import (
    CLINICAL_FEATURES_ORDER,
    create_preprocessor,
    get_transformed_feature_names
)

# Silence loky worker warnings on Windows
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

def load_and_clean_data():
    csv_path = os.path.join(DATA_DIR, 'heart.csv')
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Missing data file at {csv_path}. Please run download_data.py first.")

    df = pd.read_csv(csv_path)
    print(f"[DATA] Raw dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

    # Rename target if named 'num'
    if 'num' in df.columns and 'target' not in df.columns:
        df.rename(columns={'num': 'target'}, inplace=True)

    # Convert '?' or whitespace to NaN
    df.replace(['?', 'None', 'NA', ''], np.nan, inplace=True)

    # Cast columns to numeric
    for col in CLINICAL_FEATURES_ORDER + ['target']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Binarize target: 0 = No Disease, >0 = Disease Present
    df['target'] = (df['target'] > 0).astype(int)

    # CRITICAL: NO OUTLIER CAPPING. Clinical extremes (e.g. chol=564 mg/dL) are medically valid.
    # Keep df_raw unscaled for true physiological units
    df_raw = df.copy()

    X = df[CLINICAL_FEATURES_ORDER].copy()
    y = df['target'].copy()

    return df_raw, X, y

def train_and_benchmark():
    print("=" * 70)
    print("🫀 CLINICAL MACHINE LEARNING PIPELINE: TRAIN & BENCHMARK")
    print("=" * 70)

    df_raw, X, y = load_and_clean_data()
    print(f"[DATA] Class distribution: {y.value_counts().to_dict()} (0: No Disease, 1: Disease)")

    # Stratified 80/20 train/test split (random_state=42 everywhere)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"[SPLIT] Train samples: {len(X_train_raw)}, Test samples: {len(X_test_raw)}")

    # Save unscaled raw splits for safe EDA, visualizations and audit trails
    df_raw.to_csv(os.path.join(DATA_DIR, 'df_raw.csv'), index=False)
    X_train_raw.to_csv(os.path.join(DATA_DIR, 'X_train_raw.csv'), index=False)
    X_test_raw.to_csv(os.path.join(DATA_DIR, 'X_test_raw.csv'), index=False)
    y_train.to_csv(os.path.join(DATA_DIR, 'y_train.csv'), index=False)
    y_test.to_csv(os.path.join(DATA_DIR, 'y_test.csv'), index=False)

    # Fit preprocessor strictly on X_train to prevent data leakage
    preprocessor = create_preprocessor()
    preprocessor.fit(X_train_raw)
    joblib.dump(preprocessor, os.path.join(MODELS_DIR, 'preprocessor.pkl'))

    # Transform training and testing sets
    X_train_trans = preprocessor.transform(X_train_raw)
    X_test_trans = preprocessor.transform(X_test_raw)
    feature_names = get_transformed_feature_names(preprocessor)

    # Also save transformed data for reference
    pd.DataFrame(X_train_trans, columns=feature_names).to_csv(os.path.join(DATA_DIR, 'X_train_scaled.csv'), index=False)
    pd.DataFrame(X_test_trans, columns=feature_names).to_csv(os.path.join(DATA_DIR, 'X_test_scaled.csv'), index=False)

    with open(os.path.join(MODELS_DIR, 'feature_names.json'), 'w') as f:
        json.dump(feature_names, f, indent=2)

    # 1. BASELINE BENCHMARK MODELS
    baseline_models = {
        'Logistic Regression (Baseline)': LogisticRegression(
            C=1.0, max_iter=1000, random_state=42
        ),
        'Random Forest (Baseline)': RandomForestClassifier(
            n_estimators=100, max_depth=5, min_samples_leaf=3, random_state=42
        )
    }

    # 2. UPGRADED STATE-OF-THE-ART TABULAR BASE LEARNERS
    modern_base_learners = {
        'CatBoost': CatBoostClassifier(
            depth=4,
            l2_leaf_reg=3.0,
            iterations=200,
            learning_rate=0.03,
            random_seed=42,
            verbose=0
        ),
        'LightGBM': LGBMClassifier(
            num_leaves=15,
            learning_rate=0.03,
            subsample_for_bin=200,
            n_estimators=150,
            verbose=-1,
            random_state=42
        ),
        'XGBoost': XGBClassifier(
            max_depth=3,
            learning_rate=0.03,
            reg_alpha=0.5,
            reg_lambda=1.5,
            n_estimators=150,
            eval_metric='logloss',
            random_state=42
        ),
        'Deep Tabular Neural Net (MLP)': MLPClassifier(
            hidden_layer_sizes=(64, 32),
            alpha=1.0,
            early_stopping=True,
            max_iter=500,
            random_state=42
        )
    }

    # 3. UPGRADED LEVEL-1 CALIBRATED STACKED ENSEMBLE
    stack_estimators = [
        ('cat', modern_base_learners['CatBoost']),
        ('lgbm', modern_base_learners['LightGBM']),
        ('xgb', modern_base_learners['XGBoost']),
        ('mlp', modern_base_learners['Deep Tabular Neural Net (MLP)'])
    ]

    calibrated_meta_learner = CalibratedClassifierCV(
        estimator=LogisticRegression(C=0.5, random_state=42),
        method='sigmoid',
        cv=3
    )

    stacked_ensemble = StackingClassifier(
        estimators=stack_estimators,
        final_estimator=calibrated_meta_learner,
        cv=5,
        stack_method='predict_proba',
        n_jobs=1
    )

    all_models_to_evaluate = {
        **baseline_models,
        **modern_base_learners,
        'Stacked Super Ensemble (Calibrated)': stacked_ensemble
    }

    metrics_registry = {}
    cv_strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print("\n[TRAINING & EVALUATION] Fitting models and computing 5-Fold Stratified Cross-Validation...")

    for model_name, model_obj in all_models_to_evaluate.items():
        print(f"\n--- Model: {model_name} ---")

        # 5-Fold Cross Validation on X_train_trans
        scoring = ['accuracy', 'recall', 'precision', 'f1', 'roc_auc']
        cv_results = cross_validate(
            model_obj, X_train_trans, y_train, cv=cv_strat, scoring=scoring, n_jobs=1
        )

        cv_acc_mean = float(np.mean(cv_results['test_accuracy']))
        cv_acc_std = float(np.std(cv_results['test_accuracy']))
        cv_rec_mean = float(np.mean(cv_results['test_recall']))
        cv_rec_std = float(np.std(cv_results['test_recall']))
        cv_f1_mean = float(np.mean(cv_results['test_f1']))
        cv_f1_std = float(np.std(cv_results['test_f1']))
        cv_auc_mean = float(np.mean(cv_results['test_roc_auc']))
        cv_auc_std = float(np.std(cv_results['test_roc_auc']))

        # Fit on full training set
        model_obj.fit(X_train_trans, y_train)

        # Evaluate on held-out test set
        y_pred = model_obj.predict(X_test_trans)
        y_prob = model_obj.predict_proba(X_test_trans)[:, 1]

        acc = float(accuracy_score(y_test, y_pred))
        rec = float(recall_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred))
        f1 = float(f1_score(y_test, y_pred))
        auc = float(roc_auc_score(y_test, y_prob))
        pr_auc = float(average_precision_score(y_test, y_prob))
        brier = float(brier_score_loss(y_test, y_prob))
        cm = confusion_matrix(y_test, y_pred).tolist()

        fpr, tpr, _ = roc_curve(y_test, y_prob)

        metrics_registry[model_name] = {
            'Accuracy': acc,
            'Recall (Sensitivity)': rec,
            'Precision': prec,
            'F1-Score': f1,
            'ROC-AUC': auc,
            'PR-AUC': pr_auc,
            'Brier Calibration Loss': brier,
            'Confusion Matrix': cm,
            'CV_5Fold': {
                'Accuracy_Mean': cv_acc_mean,
                'Accuracy_Std': cv_acc_std,
                'Recall_Mean': cv_rec_mean,
                'Recall_Std': cv_rec_std,
                'F1_Mean': cv_f1_mean,
                'F1_Std': cv_f1_std,
                'ROC_AUC_Mean': cv_auc_mean,
                'ROC_AUC_Std': cv_auc_std,
            },
            'ROC_Curve': {
                'fpr': [float(x) for x in fpr],
                'tpr': [float(x) for x in tpr]
            },
            'Category': 'Baseline Benchmark' if 'Baseline' in model_name else (
                'Meta Ensemble' if 'Stacked' in model_name else 'Modern GBDT/NN'
            )
        }

        print(f"  Test Accuracy: {acc*100:.1f}% | Recall: {rec*100:.1f}% | ROC-AUC: {auc:.3f} | Brier: {brier:.3f}")
        print(f"  5-Fold CV Accuracy: {cv_acc_mean*100:.1f}% +/- {cv_acc_std*100:.1f}% | CV ROC-AUC: {cv_auc_mean:.3f}")

        # Save model artifact
        safe_name = model_name.lower().replace(' ', '_').replace('(', '').replace(')', '').replace('-', '_')
        joblib.dump(model_obj, os.path.join(MODELS_DIR, f"{safe_name}.pkl"))

    # Also save primary model as models/stacking.pkl for legacy compatibility
    joblib.dump(stacked_ensemble, os.path.join(MODELS_DIR, 'stacking.pkl'))

    # Save comprehensive metrics JSON
    with open(os.path.join(MODELS_DIR, 'model_metrics.json'), 'w') as f:
        json.dump(metrics_registry, f, indent=4)

    print("\n" + "=" * 70)
    print("✅ MODEL TRAINING & REPRODUCIBLE BENCHMARK COMPLETE!")
    print(f"📁 Artifacts saved in: {MODELS_DIR}")
    print("=" * 70)

if __name__ == '__main__':
    train_and_benchmark()
