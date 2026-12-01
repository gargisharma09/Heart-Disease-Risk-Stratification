import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
import json
import joblib
import pandas as pd
import numpy as np
import shap
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

# 13 UCI Cleveland Heart Disease Clinical Features
CLINICAL_FEATURES_ORDER = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
    'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'
]

NUMERICAL_COLS = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
CATEGORICAL_COLS = ['cp', 'restecg', 'slope', 'ca', 'thal']
BINARY_COLS = ['sex', 'fbs', 'exang']

CLINICAL_METADATA = {
    'age': {
        'name': 'Age',
        'unit': 'years',
        'type': 'numeric',
        'min': 20, 'max': 100, 'default': 55,
        'description': 'Patient age in completed years'
    },
    'sex': {
        'name': 'Biological Sex',
        'unit': '',
        'type': 'categorical',
        'options': {0: 'Female (0)', 1: 'Male (1)'},
        'default': 1,
        'description': 'Biological sex assigned at birth'
    },
    'cp': {
        'name': 'Chest Pain Type (cp)',
        'unit': '',
        'type': 'categorical',
        'options': {
            1: 'Typical Angina (1)',
            2: 'Atypical Angina (2)',
            3: 'Non-Anginal Pain (3)',
            4: 'Asymptomatic (4)'
        },
        'default': 1,
        'description': 'Clinical classification of chest discomfort'
    },
    'trestbps': {
        'name': 'Resting Blood Pressure',
        'unit': 'mmHg',
        'type': 'numeric',
        'min': 80, 'max': 220, 'default': 130,
        'description': 'Resting systemic arterial blood pressure upon hospital admission'
    },
    'chol': {
        'name': 'Serum Cholesterol',
        'unit': 'mg/dL',
        'type': 'numeric',
        'min': 100, 'max': 580, 'default': 240,
        'description': 'Fasting total serum cholesterol level'
    },
    'fbs': {
        'name': 'Fasting Blood Sugar > 120 mg/dL',
        'unit': '',
        'type': 'categorical',
        'options': {0: 'No / <= 120 mg/dL (0)', 1: 'Yes / > 120 mg/dL (1)'},
        'default': 0,
        'description': 'Screening indicator for impaired fasting glucose or diabetes'
    },
    'restecg': {
        'name': 'Resting ECG Results',
        'unit': '',
        'type': 'categorical',
        'options': {
            0: 'Normal (0)',
            1: 'ST-T Wave Abnormality (1)',
            2: 'Left Ventricular Hypertrophy (2)'
        },
        'default': 0,
        'description': '12-lead resting electrocardiographic findings'
    },
    'thalach': {
        'name': 'Max Heart Rate Achieved',
        'unit': 'bpm',
        'type': 'numeric',
        'min': 60, 'max': 220, 'default': 150,
        'description': 'Peak heart rate reached during maximal treadmill exercise test'
    },
    'exang': {
        'name': 'Exercise-Induced Angina',
        'unit': '',
        'type': 'categorical',
        'options': {0: 'No (0)', 1: 'Yes (1)'},
        'default': 0,
        'description': 'Presence of anginal pain precipitated by physical exertion'
    },
    'oldpeak': {
        'name': 'ST Depression (oldpeak)',
        'unit': 'mm',
        'type': 'numeric',
        'min': 0.0, 'max': 8.0, 'step': 0.1, 'default': 1.0,
        'description': 'Electrocardiographic ST depression induced by exercise relative to rest'
    },
    'slope': {
        'name': 'Peak Exercise ST Slope',
        'unit': '',
        'type': 'categorical',
        'options': {
            1: 'Upsloping (1)',
            2: 'Flat (2)',
            3: 'Downsloping (3)'
        },
        'default': 1,
        'description': 'Slope trajectory of the ST segment during peak exercise stress'
    },
    'ca': {
        'name': 'Major Vessels by Fluoroscopy (ca)',
        'unit': 'vessels',
        'type': 'categorical',
        'options': {
            0.0: '0 Vessels (0)',
            1.0: '1 Vessel (1)',
            2.0: '2 Vessels (2)',
            3.0: '3 Vessels (3)'
        },
        'default': 0.0,
        'description': 'Number of major coronary vessels colored by contrast fluoroscopy'
    },
    'thal': {
        'name': 'Thallium Scintigraphy (thal)',
        'unit': '',
        'type': 'categorical',
        'options': {
            3.0: 'Normal (3)',
            6.0: 'Fixed Defect (6)',
            7.0: 'Reversible Defect (7)'
        },
        'default': 3.0,
        'description': 'Nuclear perfusion imaging defect classification'
    }
}

PATIENT_PRESETS = {
    'Low-Risk Profile': {
        'age': 38, 'sex': 0, 'cp': 1, 'trestbps': 114, 'chol': 175, 'fbs': 0,
        'restecg': 0, 'thalach': 178, 'exang': 0, 'oldpeak': 0.0, 'slope': 1,
        'ca': 0.0, 'thal': 3.0
    },
    'Borderline / Moderate Risk': {
        'age': 58, 'sex': 1, 'cp': 3, 'trestbps': 140, 'chol': 255, 'fbs': 0,
        'restecg': 1, 'thalach': 135, 'exang': 1, 'oldpeak': 1.6, 'slope': 2,
        'ca': 0.0, 'thal': 3.0
    },
    'High-Risk Profile': {
        'age': 67, 'sex': 1, 'cp': 4, 'trestbps': 165, 'chol': 295, 'fbs': 1,
        'restecg': 2, 'thalach': 112, 'exang': 1, 'oldpeak': 2.8, 'slope': 2,
        'ca': 3.0, 'thal': 7.0
    }
}

def create_preprocessor():
    """
    Creates a scikit-learn ColumnTransformer that:
    1. Imputes median & scales continuous features using StandardScaler strictly on train data.
    2. Imputes most_frequent & one-hot encodes multi-class categorical features.
    3. Imputes most_frequent & passes through binary features.
    """
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('ohe', OneHotEncoder(drop=None, sparse_output=False, handle_unknown='ignore'))
    ])

    bin_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_pipeline, NUMERICAL_COLS),
            ('cat', cat_pipeline, CATEGORICAL_COLS),
            ('bin', bin_pipeline, BINARY_COLS)
        ],
        remainder='drop'
    )
    return preprocessor

def get_transformed_feature_names(preprocessor):
    """
    Retrieves human-interpretable feature names output by the preprocessor.
    """
    feature_names = []
    # Numeric features
    feature_names.extend(NUMERICAL_COLS)
    
    # Categorical features from OneHotEncoder
    cat_encoder = preprocessor.named_transformers_['cat'].named_steps['ohe']
    cat_names = cat_encoder.get_feature_names_out(CATEGORICAL_COLS).tolist()
    feature_names.extend(cat_names)
    
    # Binary features
    feature_names.extend(BINARY_COLS)
    return feature_names

def get_risk_tier(probability):
    """
    Categorizes predicted risk probability into clinical risk strata with guidance and color tokens.
    """
    prob_pct = probability * 100.0
    if prob_pct < 35.0:
        return {
            'tier': 'Low Clinical Risk',
            'badge_color': '#10b981',
            'bg_color': 'rgba(16, 185, 129, 0.12)',
            'border_color': '#10b981',
            'summary': 'Low likelihood of hemodynamically significant coronary artery disease.',
            'action': 'Maintain routine cardiovascular primary prevention lifestyle and standard 3-5 year lipid/hypertension screenings.'
        }
    elif prob_pct < 65.0:
        return {
            'tier': 'Borderline / Intermediate Risk',
            'badge_color': '#f59e0b',
            'bg_color': 'rgba(245, 158, 11, 0.12)',
            'border_color': '#f59e0b',
            'summary': 'Intermediate cardiovascular risk profile requiring secondary diagnostic investigation.',
            'action': 'Recommend exercise treadmill stress testing with myocardial perfusion imaging (SPECT) or coronary CT angiography (CCTA).'
        }
    else:
        return {
            'tier': 'High / Critical Risk',
            'badge_color': '#ef4444',
            'bg_color': 'rgba(239, 68, 68, 0.12)',
            'border_color': '#ef4444',
            'summary': 'High probability of active obstructive coronary artery disease or ischemic myocardium.',
            'action': 'Urgent cardiology evaluation indicated. Recommend diagnostic coronary angiography, intensive statin therapy, and anti-ischemic medical optimization.'
        }

def format_unscaled_patient_value(feature, val):
    """
    Formats raw clinical patient feature values into clear, human-readable medical strings.
    """
    meta = CLINICAL_METADATA.get(feature, {})
    name = meta.get('name', feature)
    unit = meta.get('unit', '')
    
    if meta.get('type') == 'categorical':
        options = meta.get('options', {})
        # handle float/int key matching
        matched_str = None
        for k, v in options.items():
            if float(k) == float(val):
                matched_str = v
                break
        val_str = matched_str if matched_str else str(val)
    elif feature == 'oldpeak':
        val_str = f"{float(val):.1f} {unit}".strip()
    else:
        val_str = f"{int(val) if float(val).is_integer() else float(val):.0f} {unit}".strip()
    return name, val_str

def explain_patient_kernel_shap(model, preprocessor, patient_df, X_train_raw, nsamples=100):
    """
    Computes local SHAP values using KernelExplainer with k-means background clusters,
    then aggregates one-hot encoded columns back into the original 13 unscaled clinical features.
    """
    # Transform background and patient
    X_train_trans = preprocessor.transform(X_train_raw)
    patient_trans = preprocessor.transform(patient_df)
    feature_names = get_transformed_feature_names(preprocessor)

    # Use k-means clustering for efficient, robust background summary
    bg_summary = shap.kmeans(X_train_trans, min(25, len(X_train_trans)))

    predict_fn = lambda x: model.predict_proba(x)[:, 1]
    explainer = shap.KernelExplainer(predict_fn, bg_summary)
    raw_shap_vals = explainer.shap_values(patient_trans, nsamples=nsamples, silent=True)

    if isinstance(raw_shap_vals, list):
        shap_array = np.array(raw_shap_vals[1] if len(raw_shap_vals) > 1 else raw_shap_vals[0])[0]
    else:
        shap_array = np.array(raw_shap_vals)[0]

    # Aggregate back to 13 raw clinical features
    aggregated_shap = {}
    for raw_col in CLINICAL_FEATURES_ORDER:
        if raw_col in CATEGORICAL_COLS:
            # Sum all one-hot encoded indicators for this category
            prefix = f"{raw_col}_"
            matched_indices = [i for i, name in enumerate(feature_names) if name.startswith(prefix)]
            if matched_indices:
                total_val = float(np.sum(shap_array[matched_indices]))
            else:
                total_val = 0.0
            aggregated_shap[raw_col] = total_val
        else:
            # Direct feature match
            try:
                idx = feature_names.index(raw_col)
                aggregated_shap[raw_col] = float(shap_array[idx])
            except ValueError:
                aggregated_shap[raw_col] = 0.0

    # Build clean dataframe with unscaled clinical values
    records = []
    base_val = float(explainer.expected_value[1] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value)

    for raw_col in CLINICAL_FEATURES_ORDER:
        val = patient_df[raw_col].iloc[0]
        disp_name, formatted_val = format_unscaled_patient_value(raw_col, val)
        contrib = aggregated_shap[raw_col]
        direction = "Elevates Risk (+)" if contrib >= 0 else "Lowers Risk (-)"
        records.append({
            'Feature': raw_col,
            'Clinical Feature': disp_name,
            'Raw Value': val,
            'Unscaled Patient Value': formatted_val,
            'SHAP Contribution': contrib,
            'Absolute Impact': abs(contrib),
            'Direction': direction
        })

    df_shap = pd.DataFrame(records).sort_values(by='Absolute Impact', ascending=False).reset_index(drop=True)
    return df_shap, base_val
