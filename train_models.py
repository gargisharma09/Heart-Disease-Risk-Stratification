import os
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, log_loss, confusion_matrix
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, StackingClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
os.makedirs(MODELS_DIR, exist_ok=True)

def train_and_evaluate():
    print("[INFO] Loading raw dataset...")
    df_path = os.path.join(DATA_DIR, 'heart.csv')
    df = pd.read_csv(df_path)

    if df['target'].max() > 1:
        df['target'] = df['target'].apply(lambda x: 1 if x > 0 else 0)

    df.replace('?', np.nan, inplace=True)
    df['ca'] = pd.to_numeric(df['ca'], errors='coerce').fillna(df['ca'].median())
    df['thal'] = pd.to_numeric(df['thal'], errors='coerce').fillna(df['thal'].median())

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

    X_train_scaled.to_csv(os.path.join(DATA_DIR, 'X_train_scaled.csv'), index=False)
    X_test_scaled.to_csv(os.path.join(DATA_DIR, 'X_test_scaled.csv'), index=False)
    y_train.to_csv(os.path.join(DATA_DIR, 'y_train.csv'), index=False)
    y_test.to_csv(os.path.join(DATA_DIR, 'y_test.csv'), index=False)
    joblib.dump(scaler, os.path.join(MODELS_DIR, 'scaler.pkl'))

    with open(os.path.join(MODELS_DIR, 'feature_names.json'), 'w') as f:
        json.dump(list(X.columns), f)

    print("[INFO] Initializing Advanced Predictive Models...")

    models = {
        'LightGBM': LGBMClassifier(n_estimators=150, learning_rate=0.03, random_state=42, verbose=-1),
        'CatBoost': CatBoostClassifier(iterations=200, learning_rate=0.04, depth=5, random_seed=42, verbose=0),
        'XGBoost': XGBClassifier(n_estimators=150, learning_rate=0.03, max_depth=4, random_state=42, eval_metric='logloss'),
        'Random Forest': RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42),
        'Extra Trees': ExtraTreesClassifier(n_estimators=150, max_depth=6, random_state=42),
        'Neural Network (MLP)': MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
    }

    metrics_dict = {}

    for name, model in models.items():
        print(f"  -> Training {name}...")
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1]

        cm = confusion_matrix(y_test, y_pred).tolist()
        metrics_dict[name] = {
            'Accuracy': float(accuracy_score(y_test, y_pred)),
            'Precision': float(precision_score(y_test, y_pred)),
            'Recall': float(recall_score(y_test, y_pred)),
            'F1-Score': float(f1_score(y_test, y_pred)),
            'ROC-AUC': float(roc_auc_score(y_test, y_prob)),
            'PR-AUC': float(average_precision_score(y_test, y_prob)),
            'Log Loss': float(log_loss(y_test, y_prob)),
            'Confusion Matrix': cm
        }

        filename = name.lower().replace(' ', '_').replace('(', '').replace(')', '') + '.pkl'
        joblib.dump(model, os.path.join(MODELS_DIR, filename))

    print("[INFO] Training Stacked Super Ensemble...")
    estimators = [
        ('lgbm', models['LightGBM']),
        ('cat', models['CatBoost']),
        ('xgb', models['XGBoost']),
        ('rf', models['Random Forest']),
        ('et', models['Extra Trees']),
        ('mlp', models['Neural Network (MLP)'])
    ]

    stack_model = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(C=0.5, random_state=42),
        cv=5
    )

    stack_model.fit(X_train_scaled, y_train)
    y_pred_stack = stack_model.predict(X_test_scaled)
    y_prob_stack = stack_model.predict_proba(X_test_scaled)[:, 1]

    cm_stack = confusion_matrix(y_test, y_pred_stack).tolist()
    metrics_dict['Stacked Ensemble'] = {
        'Accuracy': float(accuracy_score(y_test, y_pred_stack)),
        'Precision': float(precision_score(y_test, y_pred_stack)),
        'Recall': float(recall_score(y_test, y_pred_stack)),
        'F1-Score': float(f1_score(y_test, y_pred_stack)),
        'ROC-AUC': float(roc_auc_score(y_test, y_prob_stack)),
        'PR-AUC': float(average_precision_score(y_test, y_prob_stack)),
        'Log Loss': float(log_loss(y_test, y_prob_stack)),
        'Confusion Matrix': cm_stack
    }

    joblib.dump(stack_model, os.path.join(MODELS_DIR, 'stacking.pkl'))

    with open(os.path.join(MODELS_DIR, 'model_metrics.json'), 'w') as f:
        json.dump(metrics_dict, f, indent=4)

    print("[SUCCESS] Model training complete! All advanced models and metrics saved.")

if __name__ == '__main__':
    train_and_evaluate()
